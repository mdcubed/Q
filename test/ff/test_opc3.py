"""Unit and Q6 integration tests for OPC3 water and Rosemary monovalent ions (FF-05)."""

from __future__ import annotations

import math
import os
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from QligFEP.CLI.pdb_to_amber import ION_RENAME
from QligFEP.forcefields import (
    WATER_MODELS,
    IonParameters,
    WaterModel,
    get_water_model,
    list_water_models,
)
from QligFEP.forcefields.water_models import OPC3
from QligFEP.settings.settings import BIN

ROOT = Path(__file__).resolve().parents[2]
FRAG_DIR = ROOT / "src" / "QligFEP" / "FF" / "fragments"
OPC3_LIB = FRAG_DIR / "opc3.lib"
OPC3_PRM = FRAG_DIR / "opc3.prm"
AMBER_LIB = ROOT / "src" / "QligFEP" / "FF" / "AMBER14sb.lib"

QPREP = Path(os.environ.get("QPREP", str(BIN / "qprep")))
QDYN = Path(os.environ.get("QDYN", str(BIN / "qdyn")))
if not QPREP.is_file():
    _fallback_bin = ROOT.parent / "Q" / "src" / "q6" / "bin" / "q6"
    if (_fallback_bin / "qprep").is_file() and (_fallback_bin / "qdyn").is_file():
        QPREP = _fallback_bin / "qprep"
        QDYN = _fallback_bin / "qdyn"

q6_required = pytest.mark.skipif(
    not (QPREP.is_file() and QDYN.is_file()),
    reason="qprep and qdyn binaries not found",
)

EXPECTED_IONS: dict[str, tuple[str, float]] = {
    "Li+": ("LIT", 1.0),
    "Na+": ("SOD", 1.0),
    "K+": ("POT", 1.0),
    "Rb+": ("RUB", 1.0),
    "Cs+": ("CES", 1.0),
    "F-": ("FLU", -1.0),
    "Cl-": ("CHL", -1.0),
    "Br-": ("BRM", -1.0),
    "I-": ("IOD", -1.0),
}


def _parse_lib_residues(lib_text: str) -> dict[str, dict[str, object]]:
    """Minimal Q .lib parser for residue atoms, bonds, and info blocks."""
    residues: dict[str, dict[str, object]] = {}
    cur: str | None = None
    section: str | None = None
    for raw in lib_text.splitlines():
        line = raw.strip()
        if not line or line.startswith("*"):
            continue
        m = re.match(r"^\{([^}]+)\}", line)
        if m:
            cur = m.group(1)
            residues[cur] = {"atoms": [], "bonds": [], "info": {}}
            section = None
            continue
        if cur is None:
            continue
        sec = re.match(r"^\[([^]]+)\]", line)
        if sec:
            section = sec.group(1).lower()
            continue
        content = line.split("!", 1)[0].strip()
        if not content or section is None:
            continue
        parts = content.split()
        if section == "atoms" and len(parts) >= 4:
            residues[cur]["atoms"].append((parts[1], parts[2], float(parts[3])))  # type: ignore[union-attr]
        elif section == "bonds" and len(parts) >= 2:
            residues[cur]["bonds"].append((parts[0], parts[1]))  # type: ignore[union-attr]
        elif section == "info" and len(parts) >= 2:
            residues[cur]["info"][parts[0]] = parts[1]  # type: ignore[index]
    return residues


def _parse_prm_sections(prm_text: str) -> dict[str, list[str]]:
    sections: dict[str, list[str]] = {}
    cur: str | None = None
    for raw in prm_text.splitlines():
        line = raw.strip()
        if not line or line.startswith(("*", "#")):
            continue
        sec = re.match(r"^\[([^]]+)\]", line)
        if sec:
            cur = sec.group(1).lower()
            sections[cur] = []
            continue
        if cur is None:
            continue
        content = line.split("!", 1)[0].strip()
        if content:
            sections[cur].append(content)
    return sections


def test_opc3_water_model_geometry_neutrality_and_dielectric():
    wm = get_water_model("OPC3")
    assert wm is OPC3
    assert isinstance(wm, WaterModel)
    assert "OPC3" in WATER_MODELS
    assert "OPC3" in list_water_models()

    assert wm.resname == "HOH"
    assert wm.atom_names == ("O", "H1", "H2")
    assert wm.atom_types == ("OW", "HW")
    assert wm.lj_rule == "arithmetic"

    # Charge neutrality
    assert wm.q_O == pytest.approx(-0.89517)
    assert wm.q_H == pytest.approx(0.447585)
    assert wm.q_O + 2.0 * wm.q_H == pytest.approx(0.0, abs=1e-12)

    # Triangle geometry (O-H, H-H, and implied H-O-H tetrahedral angle)
    assert wm.r_OH == pytest.approx(0.978882)
    assert wm.r_HH == pytest.approx(1.598507)
    assert wm.r_HH < 2.0 * wm.r_OH
    expected_angle = math.degrees(2.0 * math.asin(wm.r_HH / (2.0 * wm.r_OH)))
    assert wm.angle_HOH == pytest.approx(expected_angle, abs=1e-5)
    assert wm.angle_HHO == pytest.approx((180.0 - wm.angle_HOH) / 2.0, abs=1e-5)

    # hydrogen_positions helper must reproduce exact r_OH and r_HH
    h1, h2 = wm.hydrogen_positions([1.0, 2.0, 3.0], [0.0, 0.0, 1.0])
    o = np.array([1.0, 2.0, 3.0])
    assert np.linalg.norm(h1 - o) == pytest.approx(wm.r_OH, abs=1e-10)
    assert np.linalg.norm(h2 - o) == pytest.approx(wm.r_OH, abs=1e-10)
    assert np.linalg.norm(h1 - h2) == pytest.approx(wm.r_HH, abs=1e-10)

    # SOLVENT_SPC requirement: zero LJ on H
    assert wm.h_lj["r_star"] == 0.0
    assert wm.h_lj["eps"] == 0.0
    assert wm.o_lj["r_star"] == pytest.approx(1.781499)
    assert wm.o_lj["eps"] == pytest.approx(0.163406)

    # OPC3 dielectric (Izadi & Onufriev, J. Chem. Phys. 2016, 145, 074501)
    assert wm.dielectric == pytest.approx(78.4)


def test_opc3_ion_table_matches_rosemary_and_amber_naming():
    wm = get_water_model("OPC3")
    assert set(wm.ions.keys()) == set(EXPECTED_IONS.keys())

    # Na+ and Cl- residue names must match pdb_to_amber.ION_RENAME / AMBER14sb.lib
    assert wm.ions["Na+"].q_name == ION_RENAME["NA"] == "SOD"
    assert wm.ions["Cl-"].q_name == ION_RENAME["CL"] == "CHL"

    for symbol, (q_name, charge) in EXPECTED_IONS.items():
        ion = wm.ions[symbol]
        assert isinstance(ion, IonParameters)
        assert ion.symbol == symbol
        assert ion.q_name == q_name
        assert ion.charge == pytest.approx(charge)
        assert ion.r_star is not None and ion.r_star > 0.0
        assert ion.eps is not None and ion.eps > 0.0
        assert ion.mass > 0.0


def test_opc3_fragments_provenance_and_consistency_with_water_model():
    assert OPC3_LIB.is_file()
    assert OPC3_PRM.is_file()

    lib_text = OPC3_LIB.read_text(encoding="utf-8")
    prm_text = OPC3_PRM.read_text(encoding="utf-8")

    # Provenance headers must cite source OFFXML, SHA-256, and generator script
    for text in (lib_text, prm_text):
        assert "openff-3.0.0-rc1.offxml" in text
        assert "e9fc46e05019ee03514529931494f2079eccb436becfd0f5b164f35f8f6f5c62" in text
        assert "scripts/build_opc3_fragments.py" in text

    residues = _parse_lib_residues(lib_text)
    assert {"HOH", "CWT"} <= set(residues.keys())
    for _, (q_name, _) in EXPECTED_IONS.items():
        assert q_name in residues

    # HOH must carry solvent 1, neutrality, and all 3 bonds (O-H1, O-H2, H1-H2) for SETTLE
    hoh = residues["HOH"]
    assert hoh["info"]["solvent"] == "1"  # type: ignore[index]
    hoh_atoms = hoh["atoms"]  # type: ignore[assignment]
    assert hoh_atoms[0] == ("O", "OW", pytest.approx(OPC3.q_O, abs=1e-6))
    assert hoh_atoms[1] == ("H1", "HW", pytest.approx(OPC3.q_H, abs=1e-6))
    assert hoh_atoms[2] == ("H2", "HW", pytest.approx(OPC3.q_H, abs=1e-6))
    assert sum(q for _, _, q in hoh_atoms) == pytest.approx(0.0, abs=1e-12)
    assert set(hoh["bonds"]) == {("O", "H1"), ("O", "H2"), ("H1", "H2")}  # type: ignore[arg-type]

    # CWT must mirror HOH without solvent 1
    cwt = residues["CWT"]
    assert "solvent" not in cwt["info"]  # type: ignore[operator]
    assert cwt["atoms"] == hoh_atoms
    assert set(cwt["bonds"]) == {("O", "H1"), ("O", "H2"), ("H1", "H2")}  # type: ignore[arg-type]

    # .prm options, atom_types, bonds (including H-H), and angles
    sections = _parse_prm_sections(prm_text)
    opts = {line.split()[0]: line.split()[1] for line in sections["options"]}
    assert opts["vdw_rule"] == "arithmetic"
    assert float(opts["scale_14"]) == pytest.approx(0.833333)
    assert float(opts["coulomb_constant"]) == pytest.approx(332.0637)

    atom_types = {}
    for line in sections["atom_types"]:
        cols = line.split()
        atom_types[cols[0]] = [float(c) for c in cols[1:7]]

    assert atom_types["HW"][0:5] == [0.0, 0.0, 0.0, 0.0, 0.0]
    assert atom_types["HW"][5] == pytest.approx(OPC3.h_lj["mass"], abs=1e-5)
    assert atom_types["OW"][0] == pytest.approx(OPC3.o_lj["r_star"], abs=1e-6)
    assert atom_types["OW"][2] == pytest.approx(OPC3.o_lj["eps"], abs=1e-6)
    assert atom_types["OW"][4] == pytest.approx(OPC3.o_lj["eps"] / 2.0, abs=1e-7)

    for symbol, (q_name, charge) in EXPECTED_IONS.items():
        res = residues[q_name]
        assert res["atoms"] == [(q_name, q_name, pytest.approx(charge, abs=1e-6))]
        ion = OPC3.ions[symbol]
        cols = atom_types[q_name]
        assert cols[0] == pytest.approx(ion.r_star, abs=1e-6)
        assert cols[2] == pytest.approx(ion.eps, abs=1e-6)
        assert cols[3] == pytest.approx(ion.r_star, abs=1e-6)
        assert cols[4] == pytest.approx(ion.eps / 2.0, abs=1e-7)
        assert cols[5] == pytest.approx(ion.mass, abs=1e-5)

    bonds = {(line.split()[0], line.split()[1]): float(line.split()[3]) for line in sections["bonds"]}
    assert bonds[("HW", "HW")] == pytest.approx(OPC3.r_HH, abs=1e-6)
    assert bonds[("HW", "OW")] == pytest.approx(OPC3.r_OH, abs=1e-6)

    angles = {(line.split()[0], line.split()[1], line.split()[2]): float(line.split()[4]) for line in sections["angles"]}
    assert angles[("HW", "OW", "HW")] == pytest.approx(OPC3.angle_HOH, abs=1e-5)
    assert angles[("HW", "HW", "OW")] == pytest.approx(OPC3.angle_HHO, abs=1e-5)


@q6_required
def test_qprep_classifies_opc3_as_solvent_spc_and_qdyn_settle_accepts_geometry(tmp_path: Path):
    standalone_prm = tmp_path / "opc3_standalone.prm"
    standalone_prm.write_text(
        OPC3_PRM.read_text(encoding="utf-8")
        + "\n[torsions]\nOW           OW           OW           OW             0.000   1.000   0.000   1.000\n\n[impropers]\n",
        encoding="utf-8",
    )

    # PDB containing all 9 monovalent ions + CWT so qprep checks every fragment
    ions_pdb = tmp_path / "ions_cwt.pdb"
    ions_pdb.write_text(
        "\n".join(
            [
                "ATOM      1  LIT LIT     1       0.000   0.000   0.000  1.00  0.00          Li",
                "ATOM      2  SOD SOD     2       4.000   0.000   0.000  1.00  0.00          Na",
                "ATOM      3  POT POT     3       8.000   0.000   0.000  1.00  0.00          K",
                "ATOM      4  RUB RUB     4      -4.000   0.000   0.000  1.00  0.00          Rb",
                "ATOM      5  CES CES     5      -8.000   0.000   0.000  1.00  0.00          Cs",
                "ATOM      6  FLU FLU     6       0.000   4.000   0.000  1.00  0.00          F",
                "ATOM      7  CHL CHL     7       0.000   8.000   0.000  1.00  0.00          Cl",
                "ATOM      8  BRM BRM     8       0.000  -4.000   0.000  1.00  0.00          Br",
                "ATOM      9  IOD IOD     9       0.000  -8.000   0.000  1.00  0.00          I",
                "ATOM     10  O   CWT    10       0.000   0.000   5.000  1.00  0.00           O",
                "ATOM     11  H1  CWT    10       0.799   0.000   5.565  1.00  0.00           H",
                "ATOM     12  H2  CWT    10      -0.799   0.000   5.565  1.00  0.00           H",
                "END",
                "",
            ]
        ),
        encoding="utf-8",
    )

    qprep_inp = (
        f"rl {OPC3_LIB}\n"
        f"rprm {standalone_prm}\n"
        f"rp {ions_pdb}\n"
        "boundary 1 0.0 0.0 0.0 16.0\n"
        "solvate 0.0 0.0 0.0 16.0 1 HOH\n"
        "maketop opc3_test\n"
        "writetop opc3_test.top\n"
        "q\n"
    )
    res_prep = subprocess.run(
        [str(QPREP)],
        input=qprep_inp,
        cwd=str(tmp_path),
        capture_output=True,
        text=True,
        check=True,
    )
    prep_log = res_prep.stdout + res_prep.stderr
    assert "qprep ended normally" in prep_log
    assert "ERROR" not in prep_log
    assert "missing" not in prep_log.lower()

    top_text = (tmp_path / "opc3_test.top").read_text(encoding="utf-8")
    assert re.search(r"^\s*0\s*=\s*solvent type\s*\(0=SPC", top_text, re.MULTILINE)

    # Pure-water OPC3 sphere for SETTLE verification in qdyn
    wat_dir = tmp_path / "wat"
    wat_dir.mkdir()
    qprep_wat = (
        f"rl {OPC3_LIB}\n"
        f"rprm {standalone_prm}\n"
        "boundary 1 0.0 0.0 0.0 16.0\n"
        "solvate 0.0 0.0 0.0 16.0 1 HOH\n"
        "maketop opc3_wat\n"
        "writetop opc3_wat.top\n"
        "q\n"
    )
    subprocess.run(
        [str(QPREP)],
        input=qprep_wat,
        cwd=str(wat_dir),
        capture_output=True,
        text=True,
        check=True,
    )
    qdyn_inp = wat_dir / "md.inp"
    qdyn_inp.write_text(
        """[MD]
steps                     10
stepsize                  2.0
temperature               298.0
bath_coupling             10.0
random_seed               101
initial_temperature       298.0
constrain_solvent         on
constraint_algorithm      lincs settle
lrf                       on

[cut-offs]
solute_solvent            10
solute_solute             10
solvent_solvent           10
q_atom                    99
lrf                       99

[sphere]
shell_force               10.0
shell_radius              16.0

[solvent]
radial_force              60.0
polarization              on
polarization_force        20.0

[intervals]
output                    5
energy                    0
trajectory                0
non_bond                  25

[files]
topology                  opc3_wat.top
final                     md.re
""",
        encoding="utf-8",
    )
    res_dyn = subprocess.run(
        [str(QDYN), "md.inp"],
        cwd=str(wat_dir),
        capture_output=True,
        text=True,
        check=True,
    )
    dyn_log = res_dyn.stdout + res_dyn.stderr
    assert "qdyn version" in dyn_log and "terminated normally" in dyn_log
    assert re.search(r"SETTLE rigid HOH molecules\s*=\s*\d+,\s*O-H\s*=\s*0\.97890 A,\s*H-H\s*=\s*1\.59850 A", dyn_log)
    assert re.search(r"Constraints by solver:\s*LINCS\s*=\s*0,\s*SETTLE\s*=\s*[1-9]\d*", dyn_log)


def test_build_opc3_fragments_script_check():
    pytest.importorskip("openff.toolkit")
    script = ROOT / "scripts" / "build_opc3_fragments.py"
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    res = subprocess.run(
        [os.sys.executable, str(script), "--check"],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "OK:" in res.stdout
