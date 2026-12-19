"""FF-06 tests: QligFEP on the force-field registry (Sage OFF230_ff14SB + OPC3 CWT + GUI v3.1)."""

from __future__ import annotations

import ast
import math
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from QligFEP.CLI import qligfep_cli, qprep_cli
from QligFEP.CLI.parser_base import parse_arguments
from QligFEP.IO import QprepError
from QligFEP.forcefields import ForceFieldSpec, get_forcefield, get_water_model
from QligFEP.forcefields.parity import read_q_topology
from QligFEP.forcefields.water_models import OPC3, TIP3P_JC
from QligFEP.gui.services import qligfep_service
from QligFEP.gui.tabs import qligfep_tab
from QligFEP.pipeline import qligfep_setup
from QligFEP.qligfep import (
    COUNTER_WATER_RESNAME,
    QligFEP,
    _format_fep_atom_type,
    check_qprep_missing_parameters,
)
from QligFEP.settings import settings as q_settings
from QligFEP.settings.settings import BIN

ROOT = Path(__file__).resolve().parents[2]
SRC_PKG = ROOT / "src" / "QligFEP"
DATA_DIR = Path(__file__).resolve().parent / "data"
T4L_PDB = DATA_DIR / "t4l_181l_amber.pdb"


def _resolve_q_bin(name: str) -> Path:
    if name.upper() in os.environ:
        return Path(os.environ[name.upper()])
    cand_bin = BIN / name
    if cand_bin.is_file():
        return cand_bin
    which = shutil.which(name)
    if which:
        return Path(which)
    fallback = ROOT.parent / "Q" / "src" / "q6" / "bin" / "q6" / name
    return fallback if fallback.is_file() else cand_bin


QPREP = _resolve_q_bin("qprep")
QDYN = _resolve_q_bin("qdyn")

OPENFF_PYTHON = Path(
    os.environ.get(
        "OPENFF_PYTHON",
        "/opt/homebrew/Cellar/micromamba/2.9.0/envs/openff_q/bin/python",
    )
)


def _has_openff() -> bool:
    try:
        import openff.toolkit  # noqa: F401

        return True
    except ImportError:
        return OPENFF_PYTHON.is_file()


q6_required = pytest.mark.skipif(
    not (QPREP.is_file() and QDYN.is_file()),
    reason="qprep and qdyn binaries not found",
)
openff_required = pytest.mark.skipif(
    not _has_openff(),
    reason="openff.toolkit not available in current python or openff_q env",
)


def _prepare_openff_ligands(out_dir: Path, offxml: str = "openff_unconstrained-2.3.0.offxml") -> None:
    """Parameterize docked benzene, toluene, benzylammonium PDBs with ``smirnoff_q``."""
    script = f"""
import os
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
from pathlib import Path
from rdkit import Chem
from rdkit.Chem import AllChem
from openff.toolkit import Molecule
from QligFEP.forcefields.smirnoff_q import build_q_parameter_set, write_lib, write_pdb, write_prm

data_dir = Path({str(DATA_DIR)!r})
out_dir = Path({str(out_dir)!r})
out_dir.mkdir(parents=True, exist_ok=True)
specs = [
    ("benzene", "c1ccccc1"),
    ("toluene", "Cc1ccccc1"),
    ("benzylammonium", "[NH3+]Cc1ccccc1"),
]
for name, smi in specs:
    pdb_mol = Chem.MolFromPDBFile(str(data_dir / f"{{name}}.pdb"), removeHs=False)
    assert pdb_mol is not None, f"Failed to read {{name}}.pdb"
    tmpl = Chem.AddHs(Chem.MolFromSmiles(smi))
    rd_mol = AllChem.AssignBondOrdersFromTemplate(tmpl, pdb_mol)
    off_mol = Molecule.from_rdkit(rd_mol, allow_undefined_stereo=False)
    off_mol.name = name
    ps = build_q_parameter_set(off_mol, forcefield={offxml!r}, ligand_name=name)
    write_lib(ps, out_dir / f"{{name}}.lib")
    write_prm(ps, out_dir / f"{{name}}.prm")
    write_pdb(ps, out_dir / f"{{name}}.pdb")
"""
    py_exe = sys.executable
    try:
        import openff.toolkit  # noqa: F401
    except ImportError:
        py_exe = str(OPENFF_PYTHON)

    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT / "src") + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env.setdefault("MPLCONFIGDIR", str(out_dir / ".mplconfig"))
    res = subprocess.run([py_exe, "-c", script], env=env, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"OpenFF ligand prep failed:\nstdout:\n{res.stdout}\nstderr:\n{res.stderr}")


def _run_10step_qdyn(inputfiles_dir: Path) -> None:
    """Run 10 steps of eq1.inp with qdyn in ``inputfiles_dir`` and verify normal termination."""
    inp_text = (inputfiles_dir / "eq1.inp").read_text(encoding="utf-8")
    step_text = re.sub(r"^(steps\s+)\d+", r"\g<1>10", inp_text, flags=re.M)
    step_text = step_text.replace("SEED_VAR", "42").replace("T_VAR", "298").replace("FEP_VAR", "FEP1.fep")
    step_text = re.sub(r"^(output\s+)\d+", r"\g<1>5", step_text, flags=re.M)
    inp_name = "eq1_10steps.inp"
    (inputfiles_dir / inp_name).write_text(step_text, encoding="utf-8")

    res = subprocess.run(
        [str(QDYN), inp_name],
        cwd=inputfiles_dir,
        capture_output=True,
        text=True,
    )
    (inputfiles_dir / "eq1_10steps.log").write_text(res.stdout + res.stderr, encoding="utf-8")
    assert res.returncode == 0, f"qdyn failed:\n{res.stdout}\n{res.stderr}"
    assert "terminated normally" in res.stdout.lower(), f"qdyn did not terminate normally:\n{res.stdout}"


# ---------------------------------------------------------------------------
# 1. Unit tests: OPC3 counter-water geometry, FEP [atom_types], ligand2 rules
# ---------------------------------------------------------------------------


def test_opc3_counter_water_geometry_charges_and_fep_columns(tmp_path: Path, monkeypatch):
    """Counter-water CWT uses OPC3 charges, geometry, and whitespace-safe FEP columns."""
    off300_lib = SRC_PKG / "FF" / "OFF300rc1.lib"
    off300_prm = SRC_PKG / "FF" / "OFF300rc1.prm"
    if not (off300_lib.is_file() and off300_prm.is_file()):
        pytest.skip("OFF300rc1 library files not present")

    opc3_spec = ForceFieldSpec(
        id="OFF300rc1_TEST",
        lib=off300_lib,
        prm=off300_prm,
        water_model="OPC3",
        ion_names={"Na+": "SOD", "Cl-": "CHL"},
        ligand_offxml="openff_unconstrained-3.0.0-rc1.offxml",
        vdw_rule="arithmetic",
        ligand2_type_rule="prefix_X",
        supports=frozenset({"qligfep"}),
        status="candidate",
    )
    monkeypatch.setattr("QligFEP.qligfep.get_forcefield", lambda ff: opc3_spec)

    work = tmp_path / "opc3_cwt"
    work.mkdir()
    for lig in ("benzene", "benzylammonium"):
        for ext in (".lib", ".prm", ".pdb"):
            shutil.copy(DATA_DIR / f"{lig}{ext}", work / f"{lig}{ext}")

    orig_cwd = os.getcwd()
    try:
        os.chdir(work)
        ql = QligFEP(
            lig1="benzene",
            lig2="benzylammonium",
            FF="OFF300rc1_TEST",
            system="water",
            cluster="LOCAL",
            sphereradius="25",
            charge_method="coalchemical_water",
        )
        writedir = ql.makedir()
        inputdir = Path(writedir) / "inputfiles"

        changes, (chg, vdw), (n1, n2) = ql.read_files()
        assert changes[1]["c1"] == "Xc1"  # prefix_X from spec.ligand2_type_rule
        ql.change_lib(changes[1], str(inputdir))
        fep_vdw = ql.change_prm(changes[1], str(inputdir))
        ql.merge_pdbs(str(inputdir))

        n_cwt = ql.place_counter_water(str(inputdir))
        assert n_cwt == 1
        assert ql.ion_type == "CHL"

        # Parse CWT coordinates from merged PDB and verify exact OPC3 geometry
        merged_lines = (inputdir / "benzene_benzylammonium.pdb").read_text(encoding="utf-8").splitlines()
        cwt_coords = {}
        for line in merged_lines:
            if line.startswith(("ATOM", "HETATM")) and line[17:20].strip() == COUNTER_WATER_RESNAME:
                aname = line[12:16].strip()
                xyz = np.array([float(line[30:38]), float(line[38:46]), float(line[46:54])])
                cwt_coords[aname] = xyz
        assert set(cwt_coords.keys()) == {"O", "H1", "H2"}

        r_oh1 = float(np.linalg.norm(cwt_coords["H1"] - cwt_coords["O"]))
        r_oh2 = float(np.linalg.norm(cwt_coords["H2"] - cwt_coords["O"]))
        r_hh = float(np.linalg.norm(cwt_coords["H1"] - cwt_coords["H2"]))
        cos_ang = np.dot(cwt_coords["H1"] - cwt_coords["O"], cwt_coords["H2"] - cwt_coords["O"]) / (r_oh1 * r_oh2)
        angle_deg = float(np.degrees(np.arccos(np.clip(cos_ang, -1.0, 1.0))))

        assert r_oh1 == pytest.approx(OPC3.r_OH, abs=1e-3)
        assert r_oh2 == pytest.approx(OPC3.r_OH, abs=1e-3)
        assert r_hh == pytest.approx(OPC3.r_HH, abs=1e-3)
        assert angle_deg == pytest.approx(OPC3.angle_HOH, abs=0.2)

        # Write a minimal top_p.pdb for write_FEP_file and verify FEP charges & [atom_types]
        shutil.copy(inputdir / "benzene_benzylammonium.pdb", inputdir / "top_p.pdb")
        ql.write_FEP_file(chg, vdw, fep_vdw, str(inputdir), n1, n2)
        fep_text = (inputdir / "FEP1.fep").read_text(encoding="utf-8")

        # State-1 and State-2 net charges must both equal 0 (benzene 0 + CWT HOH 0 vs benzylammonium +1 + Cl- -1)
        chg_lines = fep_text.split("[change_charges]")[1].split("[atom_types]")[0].strip().splitlines()
        s1_sum = sum(float(l.split()[1]) for l in chg_lines)
        s2_sum = sum(float(l.split()[2]) for l in chg_lines)
        assert s1_sum == pytest.approx(0.0, abs=1e-5)
        assert s2_sum == pytest.approx(0.0, abs=1e-5)

        # CWT Q-atoms carry OPC3 charges
        cwt_chg_rows = [l.split() for l in chg_lines[-3:]]
        assert float(cwt_chg_rows[0][1]) == pytest.approx(OPC3.q_O)
        assert float(cwt_chg_rows[1][1]) == pytest.approx(OPC3.q_H)
        assert float(cwt_chg_rows[2][1]) == pytest.approx(OPC3.q_H)

        # OPC3 CHL / OW / HW lines in [atom_types] must all split cleanly into 8 tokens (no glued columns!)
        at_lines = fep_text.split("[atom_types]")[1].split("[softcore]")[0].strip().splitlines()
        by_type = {l.split()[0]: l.split() for l in at_lines}
        assert len(by_type["CHL"]) == 8
        assert float(by_type["CHL"][1]) == pytest.approx(OPC3.ions["Cl-"].r_star)
        assert float(by_type["CHL"][2]) == pytest.approx(OPC3.ions["Cl-"].eps)
        assert float(by_type["CHL"][6]) == pytest.approx(OPC3.ions["Cl-"].eps / 2.0)
        assert float(by_type["CHL"][7]) == pytest.approx(OPC3.ions["Cl-"].mass)
        assert len(by_type["OW"]) == 8
        assert float(by_type["OW"][1]) == pytest.approx(OPC3.o_lj["r_star"])
        assert float(by_type["OW"][2]) == pytest.approx(OPC3.o_lj["eps"])
    finally:
        os.chdir(orig_cwd)


def test_format_fep_atom_type_handles_long_openff_v2_precision():
    """High-precision OpenFF v2 / OPC3 numbers (>=10 chars) remain whitespace-separated."""
    parts = ["h7", "1.4791", "0.0", "0.015975374", "1.4791", "0.0079876869", "1.0079"]
    line = _format_fep_atom_type(parts, vdw_rule="arithmetic")
    tokens = line.split()
    assert len(tokens) == 8
    assert tokens == ["h7", "1.4791", "0.015975374", "0", "0", "1.4791", "0.0079876869", "1.0079"]


def test_write_water_pdb_normalizes_water_resname_from_spec(tmp_path: Path, monkeypatch):
    """write_water_pdb strips TITLE and normalizes water residue names to spec WaterModel.resname."""
    custom_wm = OPC3.__class__(**{**OPC3.__dict__, "id": "WAT_TEST", "resname": "WAT"})
    custom_spec = get_forcefield("OFF230_ff14SB")
    monkeypatch.setattr("QligFEP.qligfep.get_water_model", lambda name: custom_wm)

    work = tmp_path / "wat_norm"
    work.mkdir()
    (work / "water.pdb").write_text(
        "TITLE 25.0 0.000 0.000 0.000\n"
        "ATOM      1  O   HOH     1       0.000   0.000   0.000  1.00  0.00           O\n"
        "ATOM      2  H1  HOH     1       0.957   0.000   0.000  1.00  0.00           H\n"
        "ATOM      3  H2  HOH     1      -0.240   0.927   0.000  1.00  0.00           H\n",
        encoding="utf-8",
    )
    orig_cwd = os.getcwd()
    try:
        os.chdir(work)
        ql = QligFEP("a", "b", FF="OFF230_ff14SB", system="water", cluster="LOCAL")
        out_dir = work / "out"
        out_dir.mkdir()
        ql.write_water_pdb(str(out_dir))
        written = (out_dir / "water.pdb").read_text(encoding="utf-8").splitlines()
        assert written[0] == "25.0 SPHERE"
        assert all("TITLE" not in l for l in written)
        assert all(l[17:20] == "WAT" for l in written[1:])
    finally:
        os.chdir(orig_cwd)


# ---------------------------------------------------------------------------
# 2. Pipeline & qprep hard-check unit tests
# ---------------------------------------------------------------------------


def test_qligfep_setup_ff_default_ligand_ff_and_geometric_conversion(tmp_path: Path, monkeypatch):
    """--ff defaults to AMBER14sb, --ligand-ff defaults to spec.ligand_offxml, and R*/eps->A/B runs only for geometric FFs."""
    p = qligfep_setup.parser()
    args_default = p.parse_args(
        ["--system", "s.pdb", "--ligands", "l.sdf", "--out", str(tmp_path / "o"), "-c", "LOCAL"]
    )
    assert args_default.ff == "AMBER14sb"
    assert args_default.ligand_ff is None
    assert qligfep_setup.resolve_ligand_offxml("AMBER14sb") is None
    assert qligfep_setup.resolve_ligand_offxml("OFF230_ff14SB") == "openff_unconstrained-2.3.0.offxml"
    assert qligfep_setup.resolve_ligand_offxml("OFF230_ff14SB", "custom.offxml") == "custom.offxml"

    # Verify stage_ligands passes -ff openff_unconstrained-2.3.0.offxml and skips lj_to_geometric for OFF230_ff14SB
    from rdkit import Chem
    from rdkit.Chem import AllChem

    mol = Chem.AddHs(Chem.MolFromSmiles("c1ccccc1"))
    AllChem.EmbedMolecule(mol, AllChem.ETKDGv3())
    mol.SetProp("_Name", "benz")
    ligands = [{"name": "benz", "mol": mol, "charge": 0, "smiles": "c1ccccc1"}]

    recorded_cmds = []
    lj_calls = []

    def fake_run(cmd, cwd, logfile):
        recorded_cmds.append(list(cmd))
        # Write minimal qparams outputs expected by stage_ligands
        pos = mol.GetConformer().GetPositions()
        pdb_lines = [
            f"HETATM{i+1:5d} C{i+1:<3d} LIG  {1:4d}    {x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00\n"
            for i, (x, y, z) in enumerate(pos)
        ]
        (cwd / "benz.pdb").write_text("".join(pdb_lines))
        (cwd / "benz.lib").write_text("{LIG} ! total charge 0.000000\n")
        (cwd / "benz.prm").write_text("[atom_types]\nc1 1.9 0.0 0.1 1.9 0.05 12.011\n")
        return ""

    monkeypatch.setattr(qligfep_setup, "run", fake_run)
    monkeypatch.setattr(qligfep_setup, "lj_to_geometric", lambda prm: lj_calls.append(prm))

    out_sage = tmp_path / "sage"
    out_sage.mkdir()
    args_sage = p.parse_args(
        ["--system", "s.pdb", "--ligands", "l.sdf", "--out", str(out_sage), "-c", "LOCAL", "--ff", "OFF230_ff14SB"]
    )
    checks_sage = qligfep_setup.stage_ligands(args_sage, out_sage, ligands, [0.0, 0.0, 0.0])
    assert ["-ff", "openff_unconstrained-2.3.0.offxml"] == recorded_cmds[0][-2:]
    assert lj_calls == []
    assert checks_sage[0]["lj_form"] == "R*/eps"
    assert checks_sage[0]["ligand_ff"] == "openff_unconstrained-2.3.0.offxml"

    # Geometric FF triggers lj_to_geometric
    out_opls = tmp_path / "opls"
    out_opls.mkdir()
    args_opls = p.parse_args(
        ["--system", "s.pdb", "--ligands", "l.sdf", "--out", str(out_opls), "-c", "LOCAL", "--ff", "OPLSAAM"]
    )
    checks_opls = qligfep_setup.stage_ligands(args_opls, out_opls, ligands, [0.0, 0.0, 0.0])
    assert len(lj_calls) == 1
    assert checks_opls[0]["lj_form"] == "A/B (converted)"


@pytest.mark.parametrize(
    "bad_line",
    [
        "Atoms of missing improper:   1   2   3   4",
        ">>> Missing torsion type for atom types c1 c2 c3 c4",
        ">>> Missing bond type for atom types c1 c2",
        ">>> Missing angle type for atom types c1 c2 c3",
        ">>> ERROR at line 10 of section bonds: Atom type X1 not found.",
        ">>>>> ERROR: Could not find atom C99",
    ],
)
def test_qprep_missing_parameter_hard_check_fails(tmp_path: Path, bad_line: str):
    """Both qligfep.check_qprep_missing_parameters and qligfep_setup.check_qprep_output catch every missing marker."""
    qout = tmp_path / "qprep.out"
    qout.write_text(f"Qprep version 6.0\n{bad_line}\n", encoding="utf-8")

    with pytest.raises(QprepError):
        check_qprep_missing_parameters(qout, "OFF230_ff14SB")

    hits = qligfep_setup.check_qprep_output(qout)
    assert len(hits) == 1


# ---------------------------------------------------------------------------
# 3. GUI v3.1 checks: registry-sourced dropdown with status, zero hardcoded FFs, zero dash in services
# ---------------------------------------------------------------------------


def test_gui_qligfep_dropdown_registry_status_and_clean_imports():
    options = qligfep_service.qligfep_forcefield_options()
    assert options
    by_val = {opt["value"]: opt["label"] for opt in options}
    assert "AMBER14sb" in by_val and "(production)" in by_val["AMBER14sb"]
    assert "OFF230_ff14SB" in by_val and "(production)" in by_val["OFF230_ff14SB"]
    for opt in options:
        spec = get_forcefield(opt["value"])
        assert opt["label"] == f"{spec.id} ({spec.status})"

    # Zero top-level dash imports in qligfep_service.py
    svc_path = Path(qligfep_service.__file__)
    tree = ast.parse(svc_path.read_text(encoding="utf-8"), filename=str(svc_path))
    for node in tree.body:
        if isinstance(node, ast.Import):
            assert not any(a.name == "dash" or a.name.startswith("dash.") for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert not (node.module == "dash" or node.module.startswith("dash."))

    # Zero hardcoded FF names in qligfep_service.py and qligfep_tab.py
    ff_pat = re.compile(r"AMBER14sb|OPLS2015|OPLS2005|OPLSAAM|CHARMM36|OFF230_ff14SB|OFF300rc1")
    for mod in (qligfep_service, qligfep_tab):
        txt = Path(mod.__file__).read_text(encoding="utf-8")
        assert not ff_pat.search(txt), f"Hardcoded FF name found in {mod.__file__}"


# ---------------------------------------------------------------------------
# 4. End-to-end T4L OpenFF integration: qprep (0 missing) + qdyn (10 steps/leg)
# ---------------------------------------------------------------------------


def _run_t4l_openff_edges_10steps_per_leg(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ff_id: str
) -> None:
    """Shared E2E helper: T4L benzene->toluene and +1 benzene->benzylammonium (CWT)."""
    spec = get_forcefield(ff_id)
    wm = get_water_model(spec.water_model)
    assert spec.ligand_offxml is not None

    monkeypatch.setitem(q_settings.CONFIGS, "QPREP", str(QPREP))
    monkeypatch.setitem(q_settings.CONFIGS, "BIN", str(QPREP.parent))
    monkeypatch.setitem(q_settings.LOCAL, "QPREP", str(QPREP))
    local_cfg = dict(q_settings.CLUSTER_DICT["LOCAL"])
    local_cfg["QPREP"] = str(QPREP)
    monkeypatch.setitem(q_settings.CLUSTER_DICT, "LOCAL", local_cfg)

    work = tmp_path / f"t4l_ff06_{ff_id}"
    work.mkdir()
    _prepare_openff_ligands(work, offxml=spec.ligand_offxml)

    shutil.copy(T4L_PDB, work / "t4l_amber.pdb")
    orig_cwd = os.getcwd()
    orig_argv = list(sys.argv)
    try:
        os.chdir(work)
        sys.argv = [
            "qprep_prot",
            "-i",
            "t4l_amber.pdb",
            "-FF",
            ff_id,
            "-r",
            "25",
            "-cog",
            "27.002",
            "5.996",
            "4.245",
        ]
        qprep_cli.main_exe()
        check_qprep_missing_parameters(work / "qprep.out", ff_id)
        shutil.copy(work / "protein_processed.pdb", work / "protein.pdb")

        # Verify solvent HOH uses expected WaterModel charges in qprep_prot topology
        prot_top = read_q_topology(work / "dualtop.top")
        assert prot_top.natoms > prot_top.natoms_solute
        assert float(prot_top.charges[prot_top.natoms_solute]) == pytest.approx(wm.q_O, abs=1e-4)
        assert float(prot_top.charges[prot_top.natoms_solute + 1]) == pytest.approx(wm.q_H, abs=1e-4)

        for lig1, lig2, cm in [
            ("benzene", "toluene", "ion_match"),
            ("benzene", "benzylammonium", "coalchemical_water"),
        ]:
            for system in ("water", "protein"):
                sub = work / f"{lig1}_{lig2}_{system}"
                sub.mkdir()
                for fn in ("protein.pdb", "water.pdb"):
                    shutil.copy(work / fn, sub / fn)
                for lig in (lig1, lig2):
                    for ext in (".pdb", ".lib", ".prm"):
                        shutil.copy(work / f"{lig}{ext}", sub / f"{lig}{ext}")

                os.chdir(sub)
                args = parse_arguments(
                    "QligFEP",
                    [
                        "-l1",
                        lig1,
                        "-l2",
                        lig2,
                        "-FF",
                        ff_id,
                        "-s",
                        system,
                        "-c",
                        "LOCAL",
                        "-r",
                        "25",
                        "-w",
                        "3",
                        "-R",
                        "1",
                        "-rs",
                        "42",
                        "-cm",
                        cm,
                        "-l",
                        "0.5",
                        "-S",
                        "sigmoidal",
                        "-rest",
                        "overlap",
                    ],
                )
                qligfep_cli.main(args)

                inputfiles = sub / f"FEP_{lig1}_{lig2}" / "inputfiles"
                assert (inputfiles / "dualtop.top").is_file()
                check_qprep_missing_parameters(inputfiles / "qprep.out", ff_id)

                leg_top = read_q_topology(inputfiles / "dualtop.top")
                assert leg_top.natoms > leg_top.natoms_solute
                assert float(leg_top.charges[leg_top.natoms_solute]) == pytest.approx(wm.q_O, abs=1e-4)

                if cm == "coalchemical_water":
                    top_pdb = (inputfiles / "top_p.pdb").read_text(encoding="utf-8")
                    assert COUNTER_WATER_RESNAME in top_pdb
                    fep_txt = (inputfiles / "FEP1.fep").read_text(encoding="utf-8")
                    assert spec.ion_names["Cl-"] in fep_txt
                    chg_block = fep_txt.split("[change_charges]")[1].split("[atom_types]")[0].strip().splitlines()
                    assert sum(float(l.split()[1]) for l in chg_block) == pytest.approx(0.0, abs=1e-4)
                    assert sum(float(l.split()[2]) for l in chg_block) == pytest.approx(0.0, abs=1e-4)
                    # CWT atoms carry the WaterModel O/H charges in state 1
                    assert float(chg_block[-3].split()[1]) == pytest.approx(wm.q_O, abs=1e-4)
                    assert float(chg_block[-2].split()[1]) == pytest.approx(wm.q_H, abs=1e-4)
                    assert float(chg_block[-1].split()[1]) == pytest.approx(wm.q_H, abs=1e-4)

                _run_10step_qdyn(inputfiles)
    finally:
        sys.argv = orig_argv
        os.chdir(orig_cwd)


@q6_required
@openff_required
def test_t4l_off230_ff14sb_edges_10steps_per_leg(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """T4L benzene->toluene and +1 benzene->benzylammonium (CWT) run 10 steps/leg on OFF230_ff14SB."""
    _run_t4l_openff_edges_10steps_per_leg(tmp_path, monkeypatch, "OFF230_ff14SB")


@q6_required
@openff_required
def test_t4l_off300rc1_edges_10steps_per_leg(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """T4L benzene->toluene and +1 benzene->benzylammonium (OPC3 CWT/CHL) run 10 steps/leg on OFF300rc1."""
    _run_t4l_openff_edges_10steps_per_leg(tmp_path, monkeypatch, "OFF300rc1")
