"""Unit, reproducibility, water/ion, Q6, and OpenMM protein parity tests for OFF230_ff14SB (FF-04)."""

from __future__ import annotations

import os
import re
import subprocess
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
        def approx(val: float, abs: float = 1e-6, rel: float = 1e-6) -> Any:
            return val

        @staticmethod
        def skip(msg: str = "") -> None:
            print(f"SKIP: {msg}")

    pytest = _FallbackPytest()  # type: ignore[assignment]
else:
    pytestmark = pytest.mark.filterwarnings(
        "ignore:Unknown pytest\\.mark\\.openff:pytest.PytestUnknownMarkWarning"
    )

ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = ROOT / "src"
SCRIPTS_DIR = ROOT / "scripts"
FF_DIR = SRC_DIR / "QligFEP" / "FF"
DATA_DIR = Path(__file__).resolve().parent / "data"

for _p in (str(SRC_DIR), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import build_off230_ff14sb  # noqa: E402
from QligFEP.forcefields import (  # noqa: E402
    FORCEFIELDS,
    ForceFieldSpec,
    get_forcefield,
    get_water_model,
    is_registered_forcefield,
    list_forcefields,
    parse_prm_options_file,
)
from QligFEP.forcefields.parity import (  # noqa: E402
    DEFAULT_BONDED_ABS_TOL,
    DEFAULT_BONDED_REL_TOL,
    DEFAULT_FORCE_ABS_TOL,
    DEFAULT_NONBONDED_ABS_FLOOR,
    DEFAULT_NONBONDED_REL_TOL,
    FS_TO_Q_INTERNAL_TIME,
    _check_qprep_missing,
    _make_vacuum_qdyn_inp,
    _zero_lib_charges,
    find_q_binary,
    read_en_records,
    read_q_restart,
    read_q_topology,
    run_q_vacuum,
)

OFF230_LIB = FF_DIR / "OFF230_ff14SB.lib"
OFF230_PRM = FF_DIR / "OFF230_ff14SB.prm"
AMBER_LIB = FF_DIR / "AMBER14sb.lib"
AMBER_PRM = FF_DIR / "AMBER14sb.prm"
T4L_PDB = DATA_DIR / "t4l_181l_amber.pdb"


def _has_q6() -> bool:
    try:
        find_q_binary("qprep")
        find_q_binary("qdyn")
        return True
    except FileNotFoundError:
        return False


def _has_openmm() -> bool:
    try:
        import openmm  # noqa: F401
        import openmm.app  # noqa: F401

        return True
    except ImportError:
        return False


q6_required = pytest.mark.skipif(not _has_q6(), reason="qprep and qdyn binaries not found")
openmm_required = pytest.mark.skipif(not _has_openmm(), reason="openmm not installed")


def _parse_lib_residues(lib_text: str) -> dict[str, dict[str, Any]]:
    residues: dict[str, dict[str, Any]] = {}
    cur: str | None = None
    section: str | None = None
    for raw in lib_text.splitlines():
        line = raw.strip()
        if not line or line.startswith("*"):
            continue
        m = re.match(r"^\{([^}]+)\}", line)
        if m:
            cur = m.group(1)
            residues[cur] = {"atoms": [], "bonds": [], "impropers": [], "info": {}}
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
            residues[cur]["atoms"].append((parts[1], parts[2], float(parts[3])))
        elif section == "bonds" and len(parts) >= 2:
            residues[cur]["bonds"].append((parts[0], parts[1]))
        elif section == "impropers" and len(parts) >= 4:
            residues[cur]["impropers"].append(tuple(parts[:4]))
        elif section == "info" and len(parts) >= 2:
            residues[cur]["info"][parts[0]] = parts[1]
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
        if line.startswith("!"):
            continue
        content = line.split("!", 1)[0].strip()
        if content:
            sections[cur].append(content)
    return sections


# ---------------------------------------------------------------------------
# 1. Registry, provenance, options, and legacy AMBER14sb immutability
# ---------------------------------------------------------------------------


def test_off230_ff14sb_registry_and_options():
    assert is_registered_forcefield("OFF230_ff14SB")
    assert "OFF230_ff14SB" in FORCEFIELDS
    for wf in ("qligfep", "qresfep", "qabfe", "membrane"):
        assert "OFF230_ff14SB" in list_forcefields(wf)

    spec = get_forcefield("OFF230_ff14SB")
    assert isinstance(spec, ForceFieldSpec)
    assert spec.status == "production"
    assert spec.water_model == "TIP3P"
    assert spec.ligand_offxml == "openff_unconstrained-2.3.0.offxml"
    assert spec.supports == frozenset({"qligfep", "qresfep", "qabfe", "membrane"})
    assert spec.vdw_rule == "arithmetic"
    assert spec.ligand2_type_rule == "prefix_X"
    assert abs(spec.scale_14 - 0.833333) < 1e-9
    assert abs(spec.coulomb_constant - 332.0637) < 1e-6
    assert spec.supports_dna and spec.supports_popc
    assert spec.lib is not None and spec.lib.is_file()
    assert spec.prm is not None and spec.prm.is_file()

    opts = parse_prm_options_file(OFF230_PRM)
    assert opts["name"] == "q-openff230-ff14sb"
    assert opts["vdw_rule"] == "arithmetic"
    assert abs(float(opts["scale_14"]) - 0.833333) < 1e-9
    assert abs(float(opts["coulomb_constant"]) - 332.0637) < 1e-6
    assert opts["improper_potential"] == "periodic"
    assert opts["improper_definition"] == "explicit"

    # Provenance & required ligand markers
    lib_text = OFF230_LIB.read_text(encoding="utf-8")
    prm_text = OFF230_PRM.read_text(encoding="utf-8")
    for txt in (lib_text, prm_text):
        assert "scripts/build_off230_ff14sb.py" in txt
        assert "openff_unconstrained-2.3.0.offxml" in txt
        assert "65b926cf38ae4bc2f6f9cac907c3cadba154cc84988dd10ab2c3895aaf2dd995" in txt
    for marker in build_off230_ff14sb.REQUIRED_LIGAND_MARKERS:
        assert marker in prm_text

    # Bug A fix: C N CT O 1.1 unordered override must be removed from OFF230_ff14SB.prm
    sections = _parse_prm_sections(prm_text)
    imp_types = [tuple(line.split()[:4]) for line in sections["impropers"]]
    assert ("C", "N", "CT", "O") not in imp_types

    # AMBER14sb legacy files must remain untouched
    amber_opts = parse_prm_options_file(AMBER_PRM)
    assert amber_opts["name"] == "q-amber14sb"
    assert abs(float(amber_opts["scale_14"]) - 0.8333) < 1e-9
    assert "coulomb_constant" not in amber_opts


# ---------------------------------------------------------------------------
# 2. Reproducibility & residue coverage
# ---------------------------------------------------------------------------


def test_build_off230_ff14sb_reproducible_and_matches_checked_in(tmp_path: Path | None = None):
    if tmp_path is None:
        with tempfile.TemporaryDirectory() as tmp:
            return test_build_off230_ff14sb_reproducible_and_matches_checked_in(Path(tmp))

    prev_epoch = os.environ.get("SOURCE_DATE_EPOCH")
    os.environ["SOURCE_DATE_EPOCH"] = "1700000000"
    try:
        lib1, prm1 = tmp_path / "run1.lib", tmp_path / "run1.prm"
        lib2, prm2 = tmp_path / "run2.lib", tmp_path / "run2.prm"
        build_off230_ff14sb.build(out_lib=lib1, out_prm=prm1)
        build_off230_ff14sb.build(out_lib=lib2, out_prm=prm2)
        assert lib1.read_bytes() == lib2.read_bytes()
        assert prm1.read_bytes() == prm2.read_bytes()
    finally:
        if prev_epoch is None:
            os.environ.pop("SOURCE_DATE_EPOCH", None)
        else:
            os.environ["SOURCE_DATE_EPOCH"] = prev_epoch

    build_off230_ff14sb.build(check_only=True)

    # All 105 residues from AMBER14sb.lib (protein, TPO/SEP, POP, DA..DTN, HOH, CWT, ions) preserved
    amber_res = _parse_lib_residues(AMBER_LIB.read_text(encoding="utf-8"))
    off_res = _parse_lib_residues(OFF230_LIB.read_text(encoding="utf-8"))
    assert set(off_res.keys()) == set(amber_res.keys())
    assert {"TPO", "SEP", "POP", "DA", "DTN", "HOH", "CWT", "SOD", "CHL", "MAG", "ZIN", "CAL"} <= set(
        off_res.keys()
    )
    # Bug B fix: spot-check PRO, PHE, TRP, CHYP improper fixes
    assert ("-C", "N", "CD", "CA") in off_res["PRO"]["impropers"]
    assert ("CD1", "CG", "CD2", "CB") in off_res["PHE"]["impropers"]
    assert ("CD2", "CG", "CB", "CD1") in off_res["TRP"]["impropers"]
    assert ("CA", "C", "O", "OXT") in off_res["CHYP"]["impropers"]


# ---------------------------------------------------------------------------
# 3. TIP3P water and ion parameter verification
# ---------------------------------------------------------------------------


def test_water_and_ion_parameters_match_sources():
    off_res = _parse_lib_residues(OFF230_LIB.read_text(encoding="utf-8"))
    sections = _parse_prm_sections(OFF230_PRM.read_text(encoding="utf-8"))

    # TIP3P HOH & CWT charges, neutrality, and bonds
    hoh = off_res["HOH"]
    cwt = off_res["CWT"]
    assert hoh["info"]["solvent"] == "1"
    assert abs(float(hoh["info"]["density"]) - 0.0335) < 1e-6
    assert "solvent" not in cwt["info"]
    for res_entry in (hoh, cwt):
        assert res_entry["atoms"] == [
            ("O", "OW", pytest.approx(-0.8340, abs=1e-6)),
            ("H1", "HW", pytest.approx(0.4170, abs=1e-6)),
            ("H2", "HW", pytest.approx(0.4170, abs=1e-6)),
        ]
        assert abs(sum(q for _, _, q in res_entry["atoms"])) < 1e-12
        assert set(res_entry["bonds"]) == {("O", "H1"), ("O", "H2"), ("H1", "H2")}

    # TIP3P geometry & LJ in .prm
    atom_types = {cols[0]: [float(x) for x in cols[1:7]] for cols in (ln.split() for ln in sections["atom_types"])}
    assert abs(atom_types["OW"][0] - 1.7683) < 1e-6
    assert abs(atom_types["OW"][2] - 0.1520) < 1e-6
    assert atom_types["HW"][0:5] == [0.0, 0.0, 0.0, 0.0, 0.0]

    bonds = {(cols[0], cols[1]): float(cols[3]) for cols in (ln.split() for ln in sections["bonds"])}
    assert abs(bonds[("HW", "OW")] - 0.9572) < 1e-6
    assert abs(bonds[("HW", "HW")] - 1.5136) < 1e-6

    angles = {(cols[0], cols[1], cols[2]): float(cols[4]) for cols in (ln.split() for ln in sections["angles"])}
    assert abs(angles[("HW", "OW", "HW")] - 104.52) < 1e-4

    # Ions: OFF230_ff14SB preserves AMBER14sb Li/Merz HFE (Na+/Cl-) and CM (Mg2+/Zn2+/Ca2+),
    # while WaterModel("TIP3P") carries Joung-Cheatham 2008 Na+/Cl- for CWT/co-alchemical swaps.
    assert abs(atom_types["SOD"][0] - 1.47) < 1e-6 and abs(atom_types["SOD"][2] - 0.030383) < 1e-7
    assert abs(atom_types["CHL"][0] - 2.252) < 1e-6 and abs(atom_types["CHL"][2] - 0.602931) < 1e-7
    assert abs(atom_types["MAG"][0] - 1.36) < 1e-6 and abs(atom_types["MAG"][2] - 0.010202) < 1e-7
    assert abs(atom_types["ZIN"][0] - 1.271) < 1e-6 and abs(atom_types["ZIN"][2] - 0.003303) < 1e-7
    assert abs(atom_types["CAL"][0] - 1.649) < 1e-6 and abs(atom_types["CAL"][2] - 0.1059287) < 1e-7

    wm = get_water_model("TIP3P")
    assert abs(wm.q_O - (-0.834)) < 1e-6
    assert abs(wm.q_H - 0.417) < 1e-6
    assert abs(wm.r_OH - 0.9572) < 1e-6
    assert abs(wm.angle_HOH - 104.52) < 1e-4
    assert abs(wm.ions["Na+"].r_star - 1.3690) < 1e-6
    assert abs(wm.ions["Na+"].eps - 0.0874393) < 1e-7
    assert abs(wm.ions["Cl-"].r_star - 2.5130) < 1e-6
    assert abs(wm.ions["Cl-"].eps - 0.0355910) < 1e-7


# ---------------------------------------------------------------------------
# 4. Q6 preparation & Bug A/B topology verification (offline, no OpenMM needed)
# ---------------------------------------------------------------------------


@q6_required
def test_qprep_t4l_and_ace_improper_k_10_5(tmp_path: Path | None = None):
    if tmp_path is None:
        with tempfile.TemporaryDirectory() as tmp:
            return test_qprep_t4l_and_ace_improper_k_10_5(Path(tmp))

    qprep = find_q_binary("qprep")
    t4l_renum = tmp_path / "t4l_renum.pdb"
    lines = []
    last_key = None
    res_num = 0
    for ln in T4L_PDB.read_text(encoding="utf-8").splitlines():
        if ln.startswith(("ATOM  ", "HETATM")):
            key = (ln[21], ln[22:27])
            if key != last_key:
                res_num += 1
                last_key = key
            lines.append(f"{ln[:22]}{res_num:4d} {ln[27:]}")
        elif not ln.startswith("TER"):
            lines.append(ln)
    t4l_renum.write_text("\n".join(lines) + "\n", encoding="utf-8")

    inp = (
        f"rl {OFF230_LIB}\n"
        f"rprm {OFF230_PRM}\n"
        f"rp {t4l_renum}\n"
        "boundary 1 0.0 0.0 0.0 200.0\n"
        "maketop t4l\n"
        "writetop t4l.top\n"
        "q\n"
    )
    res = subprocess.run([str(qprep)], input=inp, cwd=str(tmp_path), capture_output=True, text=True, check=True)
    out = res.stdout + res.stderr
    assert "Topology successfully generated" in out
    assert "missing" not in out.lower()

    top = read_q_topology(tmp_path / "t4l.top")
    assert top.natoms == 2612
    assert abs(top.scale_14 - 0.833333) < 1e-5
    assert abs(top.coulomb_constant - 332.0637) < 1e-4
    # First improper in T4L is ACE1 (CH3, C, +N, O); Bug A fix ensures k = 10.5 (not 1.1)
    first_imp_k, first_imp_phi0 = top.improper_codes[top.impropers[0].code]
    assert abs(first_imp_k - 10.5) < 1e-6
    assert abs(first_imp_phi0 - 180.0) < 1e-6


@q6_required
def test_golden_scenarios_regenerate_with_off230_ff14sb(tmp_path: Path, monkeypatch):
    import shutil
    from QligFEP.CLI import qligfep_cli, qprep_cli
    from QligFEP.CLI.parser_base import parse_arguments
    from QligFEP.qabfe.neq import QNEQABFEConfig, QNEQABFESetup
    from QligFEP.qabfe.setup import QABFEConfig, QABFESetup
    from QligFEP.qresfep import QresFEP
    from QligFEP.settings import settings as q_settings

    qprep = find_q_binary("qprep")
    q_bin_dir = qprep.parent
    monkeypatch.setitem(q_settings.CONFIGS, "QPREP", str(qprep))
    monkeypatch.setitem(q_settings.CONFIGS, "BIN", str(q_bin_dir))
    monkeypatch.setitem(q_settings.ILF_SERIAL, "QPREP", str(qprep))
    monkeypatch.setitem(q_settings.CLUSTER_DICT["ILF_SERIAL"], "QPREP", str(qprep))

    def _run_qprep_check(inp_path: Path) -> None:
        res = subprocess.run(
            [str(qprep)],
            input=inp_path.read_text(encoding="utf-8"),
            cwd=str(inp_path.parent),
            capture_output=True,
            text=True,
            timeout=120,
        )
        out = res.stdout + res.stderr
        assert res.returncode == 0 and "Topology successfully generated" in out, out[-1500:]
        assert not _check_qprep_missing(out), f"Missing parameters in {inp_path}"

    ql_work = tmp_path / "qligfep"
    ql_work.mkdir(parents=True)
    shutil.copy(T4L_PDB, ql_work / "t4l_amber.pdb")
    for lig in ("benzene", "toluene", "benzylammonium"):
        for ext in (".pdb", ".lib", ".prm"):
            shutil.copy(DATA_DIR / f"{lig}{ext}", ql_work / f"{lig}{ext}")

    orig_cwd = os.getcwd()
    try:
        os.chdir(ql_work)
        monkeypatch.setattr(
            sys,
            "argv",
            ["qprep_prot", "-i", "t4l_amber.pdb", "-FF", "OFF230_ff14SB", "-r", "25", "-cog", "27.002", "5.996", "4.245"],
        )
        qprep_cli.main_exe()
        shutil.copy(ql_work / "protein_processed.pdb", ql_work / "protein.pdb")

        for lig1, lig2, cm in [("benzene", "toluene", "ion_match"), ("benzene", "benzylammonium", "coalchemical_water")]:
            for system in ("water", "protein"):
                sub = ql_work / f"{lig1}_{lig2}_{system}"
                sub.mkdir()
                for fn in ("protein.pdb", "water.pdb"):
                    shutil.copy(ql_work / fn, sub / fn)
                for lig in (lig1, lig2):
                    for ext in (".pdb", ".lib", ".prm"):
                        shutil.copy(ql_work / f"{lig}{ext}", sub / f"{lig}{ext}")
                os.chdir(sub)
                args = parse_arguments(
                    "QligFEP",
                    [
                        "-l1", lig1, "-l2", lig2, "-FF", "OFF230_ff14SB", "-s", system,
                        "-c", "ILF_SERIAL", "-r", "25", "-w", "3", "-R", "1",
                        "-rs", "42", "-cm", cm, "-l", "0.5", "-S", "sigmoidal", "-rest", "overlap",
                    ],
                )
                qligfep_cli.main(args)
                for qp in sub.rglob("qprep.inp"):
                    _run_qprep_check(qp)

        t4l_2lzm = ROOT / "tutorials" / "soluble" / "inputs" / "2LZM_prep.pdb"
        ala39_pdb = ROOT / "test" / "qligfep" / "resources" / "t4l" / "ALA39.pdb"
        qr_work = tmp_path / "qresfep"
        qr_work.mkdir()
        shutil.copy(t4l_2lzm, qr_work / "protein_in.pdb")
        shutil.copy(ala39_pdb, qr_work / "ALA39.pdb")
        os.chdir(qr_work)
        monkeypatch.setattr(
            sys,
            "argv",
            ["qprep_prot", "-i", "protein_in.pdb", "-FF", "OFF230_ff14SB", "-r", "25", "-cog", "41.088", "31.308", "21.828"],
        )
        qprep_cli.main_exe()
        for leg in ("protein", "tripeptide"):
            leg_work = qr_work / f"leg_{leg}"
            leg_work.mkdir()
            for fn in ("top_p.pdb", "protein_processed.pdb", "water.pdb", "prep.json", "ALA39.pdb"):
                shutil.copy(qr_work / fn, leg_work / fn)
            QresFEP(
                mutation="LEU39ALA", chain="A", system=leg, force_field="OFF230_ff14SB",
                cluster="ILF_SERIAL", windows=5, replicates=1, seeds=[101], workdir=leg_work,
            ).run()
            for qp in leg_work.rglob("qprep.inp"):
                _run_qprep_check(qp)
    finally:
        os.chdir(orig_cwd)

    t4l_prot = ql_work / "protein.pdb"
    t4l_wat = ql_work / "water.pdb"
    for name, cm in [("benzene", "none"), ("benzylammonium", "coion")]:
        eq_dir = tmp_path / f"qabfe_eq_{name}"
        QABFESetup(
            QABFEConfig(
                ligand_pdb=DATA_DIR / f"{name}.pdb", ligand_lib=DATA_DIR / f"{name}.lib",
                ligand_prm=DATA_DIR / f"{name}.prm", protein_pdb=t4l_prot, water_pdb=t4l_wat,
                out_dir=eq_dir, mode="abfe", forcefield="OFF230_ff14SB", charge_mode=cm,
                sphere_radius=25.0, center=(27.002, 5.996, 4.245), replicates=1,
                smoke=True, run_pb=False, q_bin=q_bin_dir,
            )
        ).run()
        for qp in eq_dir.rglob("qprep.inp"):
            _run_qprep_check(qp)
        neq_dir = tmp_path / f"qabfe_neq_{name}"
        QNEQABFESetup(
            QNEQABFEConfig(
                ligand_pdb=DATA_DIR / f"{name}.pdb", ligand_lib=DATA_DIR / f"{name}.lib",
                ligand_prm=DATA_DIR / f"{name}.prm", protein_pdb=t4l_prot, water_pdb=t4l_wat,
                out_dir=neq_dir, mode="abfe", forcefield="OFF230_ff14SB", charge_mode=cm,
                sphere_radius=25.0, center=(27.002, 5.996, 4.245), replicates=1, n_switches=2,
                smoke=True, run_pb=False, q_bin=q_bin_dir,
            )
        ).run()
        for qp in neq_dir.rglob("qprep.inp"):
            _run_qprep_check(qp)


# ---------------------------------------------------------------------------
# 5. Live OpenMM ff14SB protein + TIP3P parity
# ---------------------------------------------------------------------------


@q6_required
@openmm_required
@pytest.mark.openff
def test_openmm_ff14sb_protein_and_tip3p_parity(tmp_path: Path | None = None):
    import openmm
    import openmm.app as app

    if tmp_path is None:
        with tempfile.TemporaryDirectory() as tmp:
            return test_openmm_ff14sb_protein_and_tip3p_parity(Path(tmp))

    ff_omm = app.ForceField("amber14/protein.ff14SB.xml", "amber14/tip3p.xml")
    qprep = find_q_binary("qprep")
    qdyn = find_q_binary("qdyn")

    # (a) T4L (181L, 2,612 atoms) aligned to Q atom ordering
    d_t4l = tmp_path / "t4l"
    d_t4l.mkdir()
    t4l_renum = d_t4l / "t4l_renum.pdb"
    t4l_lines = []
    last_key = None
    res_num = 0
    for ln in T4L_PDB.read_text(encoding="utf-8").splitlines():
        if ln.startswith(("ATOM  ", "HETATM")):
            key = (ln[21], ln[22:27])
            if key != last_key:
                res_num += 1
                last_key = key
            t4l_lines.append(f"{ln[:22]}{res_num:4d} {ln[27:]}")
        elif not ln.startswith("TER"):
            t4l_lines.append(ln)
    t4l_renum.write_text("\n".join(t4l_lines) + "\n", encoding="utf-8")

    t4l_q = d_t4l / "t4l_q.pdb"
    subprocess.run(
        [str(qprep)],
        input=f"rl {OFF230_LIB}\nrprm {OFF230_PRM}\nrp {t4l_renum}\nboundary 1 0 0 0 200\nmaketop t\nwp {t4l_q} y\nq\n",
        cwd=str(d_t4l), check=True, capture_output=True, text=True,
    )
    t4l_q.write_text(
        "\n".join(ln for ln in t4l_q.read_text(encoding="utf-8").splitlines() if not ln.startswith(("TER", "GAP"))) + "\n",
        encoding="utf-8",
    )
    subprocess.run(
        [str(qprep)],
        input=f"rl {OFF230_LIB}\nrprm {OFF230_PRM}\nrp {t4l_q}\nboundary 1 0 0 0 200\nmaketop full\nwritetop full.top\nq\n",
        cwd=str(d_t4l), check=True, capture_output=True, text=True,
    )
    top = read_q_topology(d_t4l / "full.top")
    (d_t4l / "md0.inp").write_text(_make_vacuum_qdyn_inp(top_name="full.top", steps=0, stepsize=1e-4, final_re="f0.re", sphere_radius=200.0))
    subprocess.run([str(qdyn), "md0.inp"], cwd=str(d_t4l), check=True, capture_output=True, text=True)
    _, v0 = read_q_restart(d_t4l / "f0.re", top.natoms)
    (d_t4l / "md1.inp").write_text(_make_vacuum_qdyn_inp(top_name="full.top", steps=1, stepsize=1e-4, final_re="f1.re", restart_re="f0.re", sphere_radius=200.0))
    subprocess.run([str(qdyn), "md1.inp"], cwd=str(d_t4l), check=True, capture_output=True, text=True)
    _, v1 = read_q_restart(d_t4l / "f1.re", top.natoms)
    q_forces = (v1 - v0) * top.masses[:, None] / (FS_TO_Q_INTERNAL_TIME * 1e-4)

    pdb_omm = app.PDBFile(str(t4l_q))
    sys_omm = ff_omm.createSystem(pdb_omm.topology, nonbondedMethod=app.NoCutoff, constraints=None, rigidWater=False)
    for f in sys_omm.getForces():
        if isinstance(f, openmm.NonbondedForce):
            omm_q = np.array([f.getParticleParameters(i)[0].value_in_unit(openmm.unit.elementary_charge) for i in range(f.getNumParticles())])
            assert float(np.max(np.abs(top.charges - omm_q))) < 1e-6
            for i in range(f.getNumParticles()):
                _, sig, eps = f.getParticleParameters(i)
                f.setParticleParameters(i, float(top.charges[i]), sig, eps)
            for ei in range(f.getNumExceptions()):
                p1, p2, qq, sig, eps = f.getExceptionParameters(ei)
                if abs(qq.value_in_unit(openmm.unit.elementary_charge**2)) > 0.0:
                    f.setExceptionParameters(ei, p1, p2, float(top.charges[p1]) * float(top.charges[p2]) * top.scale_14, sig, eps)
    ctx = openmm.Context(sys_omm, openmm.VerletIntegrator(0.001), openmm.Platform.getPlatformByName("Reference"))
    ctx.setPositions(top.coords * openmm.unit.angstrom)
    omm_forces = ctx.getState(getForces=True).getForces(asNumpy=True).value_in_unit(
        openmm.unit.kilocalories_per_mole / openmm.unit.angstrom
    )
    assert float(np.max(np.abs(q_forces - omm_forces))) <= DEFAULT_FORCE_ABS_TOL

    # (b) 27-water TIP3P cluster parity (CWT solute for full float64 .en)
    d_wat = tmp_path / "tip3p"
    d_wat.mkdir()
    wat_lines = []
    idx = 1
    res_idx = 1
    oh = 0.9572
    half_ang = np.radians(104.52 / 2.0)
    for ix in range(3):
        for iy in range(3):
            for iz in range(3):
                ox, oy, oz = ix * 3.1, iy * 3.1, iz * 3.1
                rot = (ix + iy + iz) * 0.4
                h1 = (ox + oh * np.sin(half_ang) * np.cos(rot), oy + oh * np.sin(half_ang) * np.sin(rot), oz + oh * np.cos(half_ang))
                h2 = (ox - oh * np.sin(half_ang) * np.cos(rot), oy - oh * np.sin(half_ang) * np.sin(rot), oz + oh * np.cos(half_ang))
                wat_lines.append(f"ATOM  {idx:5d}  O   HOH  {res_idx:4d}    {ox:8.3f}{oy:8.3f}{oz:8.3f}  1.00  0.00           O")
                wat_lines.append(f"ATOM  {idx+1:5d}  H1  HOH  {res_idx:4d}    {h1[0]:8.3f}{h1[1]:8.3f}{h1[2]:8.3f}  1.00  0.00           H")
                wat_lines.append(f"ATOM  {idx+2:5d}  H2  HOH  {res_idx:4d}    {h2[0]:8.3f}{h2[1]:8.3f}{h2[2]:8.3f}  1.00  0.00           H")
                idx += 3
                res_idx += 1
    wat_lines.append("END")
    wat_pdb = d_wat / "wat.pdb"
    wat_pdb.write_text("\n".join(wat_lines) + "\n", encoding="utf-8")
    cwt_pdb = d_wat / "cwt.pdb"
    cwt_pdb.write_text(wat_pdb.read_text(encoding="utf-8").replace(" HOH ", " CWT "), encoding="utf-8")
    q_res = run_q_vacuum(OFF230_LIB, OFF230_PRM, cwt_pdb, workdir=d_wat / "q_cwt")
    assert not q_res.missing_warnings

    pdb_w = app.PDBFile(str(wat_pdb))
    sys_w = ff_omm.createSystem(pdb_w.topology, nonbondedMethod=app.NoCutoff, constraints=None, rigidWater=False)
    for f in sys_w.getForces():
        if isinstance(f, openmm.NonbondedForce):
            f.setForceGroup(1)
        else:
            f.setForceGroup(0)
    ctx_w = openmm.Context(sys_w, openmm.VerletIntegrator(0.001), openmm.Platform.getPlatformByName("Reference"))
    ctx_w.setPositions(q_res.topology.coords * openmm.unit.angstrom)
    omm_nb = ctx_w.getState(getEnergy=True, groups={1}).getPotentialEnergy().value_in_unit(
        openmm.unit.kilocalories_per_mole
    )
    q_nb = q_res.el + q_res.vdw
    assert abs(q_nb - omm_nb) / max(abs(omm_nb), 1e-12) <= DEFAULT_NONBONDED_REL_TOL


if __name__ == "__main__":
    test_off230_ff14sb_registry_and_options()
    test_build_off230_ff14sb_reproducible_and_matches_checked_in()
    test_water_and_ion_parameters_match_sources()
    if _has_q6():
        test_qprep_t4l_and_ace_improper_k_10_5()
        if _has_openmm():
            test_openmm_ff14sb_protein_and_tip3p_parity()
    print("OK: test_off230_ff14sb passed")
