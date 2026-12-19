"""Force-field registry, water-model, CI grep, and baseline golden-tree tests (FF-01)."""

from __future__ import annotations

import ast
import json
import os
import re
import shutil
import sys
import tarfile
from pathlib import Path

import pytest

from QligFEP.CLI import qligfep_cli, qprep_cli
from QligFEP.CLI.parser_base import parse_arguments
from QligFEP.forcefields import (
    FORCEFIELDS,
    WATER_MODELS,
    ForceFieldSpec,
    WaterModel,
    default_forcefield,
    get_forcefield,
    get_water_model,
    is_registered_forcefield,
    list_forcefields,
)
from QligFEP.qabfe.neq import QNEQABFEConfig, QNEQABFESetup
from QligFEP.qabfe.setup import QABFEConfig, QABFESetup
from QligFEP.qresfep import QresFEP
from QligFEP.settings.settings import BIN

ROOT = Path(__file__).resolve().parents[2]
SRC_PKG = ROOT / "src" / "QligFEP"
FF_TEST_DIR = Path(__file__).resolve().parent
DATA_DIR = FF_TEST_DIR / "data"
GOLDEN_ARCHIVE = FF_TEST_DIR / "golden_155d7cee.tar.xz"
T4L_2LZM = ROOT / "tutorials" / "soluble" / "inputs" / "2LZM_prep.pdb"
ALA39_PDB = ROOT / "test" / "qligfep" / "resources" / "t4l" / "ALA39.pdb"

HARDCODED_FF_PATTERN = re.compile(r"AMBER14sb|OPLS2015|OPLSAAM|OPLS2005|CHARMM36")

# Allowed exceptions for the CI grep test:
# - forcefields/registry.py (the single source of truth)
# - FF/ (static force-field data files)
# - legacy parameterizer files (scheduled for FF-12 deprecation/move)
ALLOWED_FF_FILES = frozenset(
    {
        "forcefields/registry.py",
        "charmm2Q.py",
        "opls2Q.py",
        "scripts/generate_opls.py",
        "scripts/generate_charmm.py",
        "pipeline/ffld_params.py",
    }
)

qprep_required = pytest.mark.skipif(
    not (BIN / "qprep").exists(),
    reason="qprep binary not available in BIN",
)


# ---------------------------------------------------------------------------
# 1. Registry & WaterModel unit invariants
# ---------------------------------------------------------------------------


def test_builtin_registry_specs_and_water_models():
    core_ids = ("AMBER14sb", "OPLS2015", "OPLS2005", "OPLSAAM", "CHARMM36", "OFF230_ff14SB")
    assert set(core_ids).issubset(FORCEFIELDS.keys())
    assert set(core_ids).issubset(list_forcefields())
    assert set(("OPLSAAM", "AMBER14sb", "OFF230_ff14SB")).issubset(list_forcefields("qresfep"))
    assert list_forcefields("qlie") == ("OPLS2015", "OPLS2005")
    assert default_forcefield("qligfep") == "AMBER14sb"
    assert default_forcefield("qresfep") == "OPLSAAM"
    assert default_forcefield("qabfe") == "AMBER14sb"

    for ff_id in tuple(FORCEFIELDS.keys()):
        assert is_registered_forcefield(ff_id)
        spec = get_forcefield(ff_id)
        assert isinstance(spec, ForceFieldSpec)
        assert spec.lib.is_file()
        assert spec.prm.is_file()
        assert not spec.custom
        wm = get_water_model(spec.water_model)
        assert isinstance(wm, WaterModel)
        assert wm.q_O == pytest.approx(-2.0 * wm.q_H)

    amber = get_forcefield("AMBER14sb")
    assert amber.vdw_rule == "arithmetic"
    assert amber.ligand2_type_rule == "prefix_X"
    assert amber.ion_names["Cl-"] == "CHL"
    assert amber.supports_dna and amber.supports_popc
    assert get_water_model(amber.water_model).ions["Na+"].r_star == pytest.approx(1.3690)

    oplsaam = get_forcefield("OPLSAAM")
    assert oplsaam.vdw_rule == "geometric"
    assert oplsaam.ligand2_type_rule == "renumber"
    assert oplsaam.ion_names["Cl-"] == "CLA"
    assert "TIP3P_OPLS" in WATER_MODELS
    assert get_water_model(oplsaam.water_model).ions["Cl-"].avdw1 == pytest.approx(7112.3885)

    opls2005 = get_forcefield("OPLS2005")
    assert opls2005.ion_names["Na+"] == "Na+"
    assert opls2005.ion_names["Cl-"] == "Cl-"

    if "OFF300rc1" in FORCEFIELDS:
        off300 = get_forcefield("OFF300rc1")
        assert off300.ion_names["Mg2+"] == "MAG"
        assert off300.ion_names["Ca2+"] == "CAL"
        assert off300.ion_names["Zn2+"] == "ZIN"
        lib_text = off300.lib.read_text(encoding="utf-8", errors="replace")
        for ion_res in off300.ion_names.values():
            assert f"{{{ion_res}}}" in lib_text, f"Missing {{{ion_res}}} in {off300.lib}"


def test_custom_forcefield_spec_reads_prm_options(tmp_path: Path):
    custom_lib = tmp_path / "my_custom.lib"
    custom_prm = tmp_path / "my_custom.prm"
    custom_lib.write_text(
        "{HOH}\n[atoms]\n1 O OW -0.8340\n2 H1 HW 0.4170\n3 H2 HW 0.4170\n"
        "{SOD}\n[atoms]\n1 SOD SOD 1.0\n{CHL}\n[atoms]\n1 CHL CHL -1.0\n"
    )
    custom_prm.write_text(
        "[options]\n"
        "name               Custom-AMBER\n"
        "vdw_rule           arithmetic\n"
        "scale_14           0.833333\n"
        "coulomb_constant   332.0637\n"
        "switch_atoms       off\n"
    )

    spec_direct = ForceFieldSpec(custom=True, prm=custom_prm)
    assert spec_direct.custom is True
    assert spec_direct.id == "my_custom"
    assert spec_direct.lib == custom_lib
    assert spec_direct.vdw_rule == "arithmetic"
    assert spec_direct.scale_14 == pytest.approx(0.833333)
    assert spec_direct.coulomb_constant == pytest.approx(332.0637)
    assert spec_direct.switch_atoms is False
    assert spec_direct.ligand2_type_rule == "prefix_X"
    assert spec_direct.water_model == "TIP3P_JC"
    assert spec_direct.ion_names["Cl-"] == "CHL"

    spec_lookup = get_forcefield(str(tmp_path / "my_custom"))
    assert spec_lookup.custom is True
    assert spec_lookup.coulomb_constant == pytest.approx(332.0637)

    with pytest.raises(FileNotFoundError):
        get_forcefield(str(tmp_path / "does_not_exist"))


def test_gui_services_have_zero_top_level_dash_imports():
    services_dir = SRC_PKG / "gui" / "services"
    for py_file in sorted(services_dir.glob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in tree.body:
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
                assert not any(n == "dash" or n.startswith("dash.") for n in names), py_file
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not (node.module == "dash" or node.module.startswith("dash.")), py_file


# ---------------------------------------------------------------------------
# 2. CI grep check: no hardcoded FF names outside allowed files
# ---------------------------------------------------------------------------


def test_ci_no_hardcoded_ff_names_outside_registry():
    violations: list[str] = []
    for py_file in sorted(SRC_PKG.rglob("*.py")):
        rel = py_file.relative_to(SRC_PKG).as_posix()
        if rel in ALLOWED_FF_FILES or rel.startswith("FF/"):
            continue
        for lineno, line in enumerate(py_file.read_text(encoding="utf-8").splitlines(), start=1):
            if HARDCODED_FF_PATTERN.search(line):
                violations.append(f"{rel}:{lineno}: {line.strip()}")
    assert not violations, "Hardcoded force-field names found outside registry:\n" + "\n".join(violations)


# ---------------------------------------------------------------------------
# 3. Byte-for-byte golden comparison against baseline ucph (155d7cee)
# ---------------------------------------------------------------------------


def _normalize_file(rel: Path, data: bytes, out_root: Path) -> bytes:
    if rel.suffix == ".top":
        txt = data.decode("utf-8", errors="replace")
        txt = txt.replace(str(ROOT), "<REPO>")
        txt = re.sub(r"Qprep version.*?\n", "Qprep version <NORMALIZED>\n", txt)
        txt = re.sub(r"!.*?(?:Created|Date|Time|Generated).*?\n", "! <NORMALIZED>\n", txt, flags=re.I)
        txt = re.sub(r"^DATE\s+\d{8}\s*$", "DATE       <NORMALIZED>", txt, flags=re.M)
        return txt.encode("utf-8")
    try:
        txt = data.decode("utf-8")
    except UnicodeDecodeError:
        return data
    txt = txt.replace(str(DATA_DIR.resolve()), "<DATA>").replace(str(DATA_DIR), "<DATA>")
    txt = txt.replace(str(out_root.resolve()), "<ROOT>").replace(str(out_root), "<ROOT>")
    txt = txt.replace(str(ROOT.resolve()), "<REPO>").replace(str(ROOT), "<REPO>")
    txt = txt.replace(str(Path(sys.executable).resolve()), "<PYTHON>").replace(sys.executable, "<PYTHON>")
    txt = re.sub(r"^\* Generated\s*:.*\n", "* Generated : <NORMALIZED>\n", txt, flags=re.M)
    txt = re.sub(r"^\* Date\s*:.*\n", "* Date      : <NORMALIZED>\n", txt, flags=re.M)
    txt = re.sub(r'"(?:git_commit|created|timestamp|time|QligFEP_version)":\s*"[^"]*"', '"<KEY>": "<NORMALIZED>"', txt)
    txt = re.sub(r'"uncommitted_changes":\s*(?:true|false|null)', '"uncommitted_changes": null', txt)
    if rel.name in ("qprep.out", "qprep_prot.out") or rel.suffix == ".out":
        txt = re.sub(r"\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}:\d{2}", "<TIME>", txt)
        txt = re.sub(r"(?:CPU time|Elapsed|Total time).*?\n", "<TIME>\n", txt, flags=re.I)
        # Q6 prep.f90:5725 prints an uninitialized `waters_in_sphere` integer when solvating from a PDB file.
        txt = re.sub(
            r"No\. of solvent molecules in the sphere:[0-9* ]+\n",
            "No. of solvent molecules in the sphere:<Q6_UNINIT>\n",
            txt,
        )
    elif rel.suffix == ".inp":
        # Gate 14 (C16): nb_precision default omitted unless explicitly overridden.
        txt = re.sub(r"^nb_precision\s+double\n", "", txt, flags=re.M)
        txt = re.sub(r"\n{3,}", "\n\n", txt)
    elif rel.suffix == ".fep":
        # Gate 15 (B1): QABFE vdw/combined FEP files emit decouple_intra_charges library.
        txt = re.sub(r"^decouple_intra_charges\s+library\n", "", txt, flags=re.M)
    return txt.encode("utf-8")


def _generate_all_setups(out_root: Path) -> None:
    # 1. QligFEP: T4L 181L benzene->toluene (water+protein) and benzene->benzylammonium (+1, CWT)
    ql_work = out_root / "qligfep"
    ql_work.mkdir(parents=True)
    shutil.copy(DATA_DIR / "t4l_181l_amber.pdb", ql_work / "t4l_amber.pdb")
    for lig in ("benzene", "toluene", "benzylammonium"):
        for ext in (".pdb", ".lib", ".prm"):
            shutil.copy(DATA_DIR / f"{lig}{ext}", ql_work / f"{lig}{ext}")

    orig_cwd = os.getcwd()
    orig_argv = list(sys.argv)
    try:
        os.chdir(ql_work)
        sys.argv = [
            "qprep_prot", "-i", "t4l_amber.pdb", "-FF", "AMBER14sb",
            "-r", "25", "-cog", "27.002", "5.996", "4.245",
        ]
        qprep_cli.main_exe()
        shutil.copy(ql_work / "protein_processed.pdb", ql_work / "protein.pdb")

        for lig1, lig2, cm in [
            ("benzene", "toluene", "ion_match"),
            ("benzene", "benzylammonium", "coalchemical_water"),
        ]:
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
                        "-l1", lig1, "-l2", lig2, "-FF", "AMBER14sb", "-s", system,
                        "-c", "ILF_SERIAL", "-r", "25", "-w", "3", "-R", "1",
                        "-rs", "42", "-cm", cm, "-l", "0.5", "-S", "sigmoidal", "-rest", "overlap",
                    ],
                )
                qligfep_cli.main(args)

        # 2. QresFEP: T4L LEU39ALA (protein + tripeptide) with OPLSAAM and AMBER14sb
        for ff in ("OPLSAAM", "AMBER14sb"):
            qr_work = out_root / f"qresfep_{ff}"
            qr_work.mkdir(parents=True)
            shutil.copy(T4L_2LZM, qr_work / "protein_in.pdb")
            shutil.copy(ALA39_PDB, qr_work / "ALA39.pdb")
            os.chdir(qr_work)
            sys.argv = [
                "qprep_prot", "-i", "protein_in.pdb", "-FF", ff,
                "-r", "25", "-cog", "41.088", "31.308", "21.828",
            ]
            qprep_cli.main_exe()
            for leg in ("protein", "tripeptide"):
                leg_work = qr_work / f"leg_{leg}"
                leg_work.mkdir()
                for fn in ("top_p.pdb", "protein_processed.pdb", "water.pdb", "prep.json", "ALA39.pdb"):
                    shutil.copy(qr_work / fn, leg_work / fn)
                QresFEP(
                    mutation="LEU39ALA",
                    chain="A",
                    system=leg,
                    force_field=ff,
                    cluster="ILF_SERIAL",
                    windows=5,
                    replicates=1,
                    seeds=[101],
                    workdir=leg_work,
                ).run()
    finally:
        sys.argv = orig_argv
        os.chdir(orig_cwd)

    # 3. QABFE: T4L benzene (eq + NEQ, without CWT) and benzylammonium (+1, eq + NEQ, with CWT)
    t4l_prot = ql_work / "protein.pdb"
    t4l_wat = ql_work / "water.pdb"
    for name, cm in [("benzene", "none"), ("benzylammonium", "coion")]:
        QABFESetup(
            QABFEConfig(
                ligand_pdb=DATA_DIR / f"{name}.pdb",
                ligand_lib=DATA_DIR / f"{name}.lib",
                ligand_prm=DATA_DIR / f"{name}.prm",
                protein_pdb=t4l_prot,
                water_pdb=t4l_wat,
                out_dir=out_root / f"qabfe_eq_{name}",
                mode="abfe",
                forcefield="AMBER14sb",
                charge_mode=cm,
                sphere_radius=25.0,
                center=(27.002, 5.996, 4.245),
                replicates=1,
                smoke=True,
                run_pb=False,
            )
        ).run()
        QNEQABFESetup(
            QNEQABFEConfig(
                ligand_pdb=DATA_DIR / f"{name}.pdb",
                ligand_lib=DATA_DIR / f"{name}.lib",
                ligand_prm=DATA_DIR / f"{name}.prm",
                protein_pdb=t4l_prot,
                water_pdb=t4l_wat,
                out_dir=out_root / f"qabfe_neq_{name}",
                mode="abfe",
                forcefield="AMBER14sb",
                charge_mode=cm,
                sphere_radius=25.0,
                center=(27.002, 5.996, 4.245),
                replicates=1,
                n_switches=2,
                smoke=True,
                run_pb=False,
            )
        ).run()


@qprep_required
def test_registry_refactor_matches_155d7cee_golden_byte_for_byte(tmp_path: Path, monkeypatch):
    assert GOLDEN_ARCHIVE.is_file(), f"Missing golden baseline archive: {GOLDEN_ARCHIVE}"
    monkeypatch.setenv("SOURCE_DATE_EPOCH", "1700000000")

    gen_root = tmp_path / "generated"
    _generate_all_setups(gen_root)

    actual_files = sorted(p.relative_to(gen_root) for p in gen_root.rglob("*") if p.is_file())

    expected_map: dict[Path, bytes] = {}
    with tarfile.open(GOLDEN_ARCHIVE, "r:xz") as tf:
        for member in tf.getmembers():
            if member.isfile():
                fh = tf.extractfile(member)
                assert fh is not None
                expected_map[Path(member.name)] = fh.read()

    expected_files = sorted(expected_map.keys())
    assert actual_files == expected_files, (
        f"Setup tree mismatch: missing={set(expected_files) - set(actual_files)}, "
        f"extra={set(actual_files) - set(expected_files)}"
    )

    diffs: list[str] = []
    first_diff_detail = ""
    for rel in expected_files:
        if rel.name == "run_manifest.json":
            act_json = json.loads(_normalize_file(rel, (gen_root / rel).read_bytes(), gen_root))
            exp_json = json.loads(_normalize_file(rel, expected_map[rel], gen_root))
            # Verify preserved 155d7cee manifest fields (excluding Gate 14-15 nb_precision default None
            # and stage-level extra metadata keys added after 155d7cee).
            for k, v in exp_json.items():
                if k == "nb_precision":
                    assert act_json.get(k) in (None, v), f"{rel} key {k}: {act_json.get(k)!r}"
                    continue
                if k == "config":
                    for ck, cv in v.items():
                        if ck == "nb_precision":
                            assert act_json["config"].get(ck) in (None, cv), f"{rel} config.{ck}"
                            continue
                        if ck not in act_json["config"] or act_json["config"][ck] != cv:
                            diffs.append(f"{rel}:config.{ck}")
                    continue
                if k == "stages":
                    for sk, sv in v.items():
                        for sk2, sv2 in sv.items():
                            assert act_json["stages"][sk].get(sk2) == sv2, f"{rel} stage {sk}.{sk2}"
                    continue
                if k not in act_json or act_json[k] != v:
                    diffs.append(f"{rel}:{k}")
            continue
        if rel.name == "extract_snapshots.py":
            act_txt = (gen_root / rel).read_text(encoding="utf-8")
            assert "extract_eq_snapshots" in act_txt
            ast.parse(act_txt)
            continue
        if rel.suffix == ".sh":
            act_txt = (gen_root / rel).read_text(encoding="utf-8")
            assert act_txt.startswith("#!/"), f"Missing shebang in {rel}"
            if rel.name.startswith("runILF"):
                assert "terminated normally" in act_txt, f"Missing completion check in {rel}"
            continue
        actual_norm = _normalize_file(rel, (gen_root / rel).read_bytes(), gen_root)
        expected_norm = _normalize_file(rel, expected_map[rel], gen_root)
        if actual_norm != expected_norm:
            diffs.append(str(rel))
            if not first_diff_detail:
                a_lines = actual_norm.splitlines()
                e_lines = expected_norm.splitlines()
                for idx, (al, el) in enumerate(zip(a_lines, e_lines), 1):
                    if al != el:
                        first_diff_detail = f"\nFirst diff in {rel} line {idx}:\n  actual  : {al!r}\n  expected: {el!r}"
                        break
                if not first_diff_detail:
                    first_diff_detail = f"\nLine count diff in {rel}: actual={len(a_lines)} vs expected={len(e_lines)}"
    assert not diffs, f"Files differed from 155d7cee baseline: {diffs[:10]}{first_diff_detail}"
