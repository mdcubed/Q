"""QABFE OpenFF Migration tests (FF-08, Sage OFF230_ff14SB + OPC3 CWT/Born/GUI)."""

from __future__ import annotations

import ast
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from QligFEP.CLI import qprep_cli
from QligFEP.forcefields import (
    FORCEFIELDS,
    ForceFieldSpec,
    default_forcefield,
    get_forcefield,
    get_water_model,
)
from QligFEP.forcefields.parity import _check_qprep_missing, find_q_binary, read_q_topology
from QligFEP.gui import has_dash
from QligFEP.gui.services import qabfe_service
from QligFEP.gui.tabs import qabfe_tab
from QligFEP.qabfe import (
    QABFEConfig,
    QABFESetup,
    QNEQABFEConfig,
    QNEQABFESetup,
    analytical_born_sphere,
    build_coion_water_leg_position,
    extract_engine_born_params,
    write_cwt_parameters,
)
from QligFEP.qabfe import charge_correction as cc
from QligFEP.settings import settings as q_settings

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(__file__).resolve().parent / "data"
PARITY_LIG_DIR = DATA_DIR / "parity_openff230" / "ligands"
FF_DIR = ROOT / "src" / "QligFEP" / "FF"
T4L_PDB = DATA_DIR / "t4l_181l_amber.pdb"
T4L_CENTER = (27.002, 5.996, 4.245)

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


def _has_q6() -> bool:
    try:
        find_q_binary("qprep")
        find_q_binary("qdyn")
        return True
    except FileNotFoundError:
        return False


q6_required = pytest.mark.skipif(not _has_q6(), reason="qprep and qdyn binaries not found")
openff_required = pytest.mark.skipif(
    not _has_openff(),
    reason="openff.toolkit not available in current python or openff_q env",
)


def _prepare_openff_ligands(out_dir: Path, offxml: str) -> None:
    """Parameterize benzene and benzylammonium PDBs with ``smirnoff_q``."""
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
for name, smi in (
    ("benzene", "c1ccccc1"),
    ("benzylammonium", "[NH3+]Cc1ccccc1"),
):
    pdb_mol = Chem.MolFromPDBFile(str(data_dir / f"{{name}}.pdb"), removeHs=False)
    assert pdb_mol is not None, f"Failed to read {{name}}.pdb"
    tmpl = Chem.AddHs(Chem.MolFromSmiles(smi))
    rd_mol = AllChem.AssignBondOrdersFromTemplate(tmpl, pdb_mol)
    off_mol = Molecule.from_rdkit(rd_mol, allow_undefined_stereo=False)
    off_mol.name = name
    ps = build_q_parameter_set(off_mol, forcefield={offxml!r}, residue_name="LIG", ligand_name=name)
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


def _parse_cwt_lib_atoms(lib_text: str) -> list[tuple[str, str, float]]:
    atoms: list[tuple[str, str, float]] = []
    in_atoms = False
    for raw in lib_text.splitlines():
        s = raw.strip()
        if not s or s.startswith("*"):
            continue
        if s.startswith("["):
            in_atoms = s.lower() == "[atoms]"
            continue
        if in_atoms:
            parts = s.split("!", 1)[0].split()
            if len(parts) >= 4:
                atoms.append((parts[1], parts[2], float(parts[3])))
    return atoms


def _parse_prm_sections(prm_text: str) -> dict[str, list[list[str]]]:
    sections: dict[str, list[list[str]]] = {}
    cur: str | None = None
    for raw in prm_text.splitlines():
        s = raw.strip()
        if not s or s.startswith(("*", "#")):
            continue
        if s.startswith("[") and s.endswith("]"):
            cur = s[1:-1].lower()
            sections.setdefault(cur, [])
            continue
        if cur is None or s.startswith("!"):
            continue
        content = s.split("!", 1)[0].strip()
        if content:
            sections[cur].append(content.split())
    return sections


def _prepare_t4l_inputs(work_dir: Path, forcefield: str, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    qprep = find_q_binary("qprep")
    monkeypatch.setitem(q_settings.CONFIGS, "QPREP", str(qprep))
    monkeypatch.setitem(q_settings.CONFIGS, "BIN", str(qprep.parent))

    work_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy(T4L_PDB, work_dir / "t4l_amber.pdb")
    orig_cwd = os.getcwd()
    try:
        os.chdir(work_dir)
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "qprep_prot",
                "-i",
                "t4l_amber.pdb",
                "-FF",
                forcefield,
                "-r",
                "25",
                "-cog",
                *(str(c) for c in T4L_CENTER),
            ],
        )
        qprep_cli.main_exe()
    finally:
        os.chdir(orig_cwd)

    qprep_prot_out = (work_dir / "qprep.out").read_text(encoding="utf-8", errors="replace")
    assert not _check_qprep_missing(qprep_prot_out)
    return work_dir / "protein_processed.pdb", work_dir / "water.pdb"


def _filter_clashing_waters(water_pdb: Path, lig_pdb: Path, out_pdb: Path, min_dist: float = 2.6) -> Path:
    """Remove any apo solvent waters that overlap a docked ligand."""
    lig_xyz = np.array(
        [
            [float(ln[30:38]), float(ln[38:46]), float(ln[46:54])]
            for ln in lig_pdb.read_text(encoding="utf-8").splitlines()
            if ln.startswith(("ATOM  ", "HETATM"))
        ],
        dtype=float,
    )
    raw_lines = water_pdb.read_text(encoding="utf-8").splitlines()
    header = [ln for ln in raw_lines if not ln.startswith(("ATOM  ", "HETATM"))]
    atom_lines = [ln for ln in raw_lines if ln.startswith(("ATOM  ", "HETATM"))]
    kept: list[str] = []
    for i in range(0, len(atom_lines), 3):
        grp = atom_lines[i : i + 3]
        grp_xyz = np.array(
            [[float(ln[30:38]), float(ln[38:46]), float(ln[46:54])] for ln in grp],
            dtype=float,
        )
        if float(np.min(np.linalg.norm(lig_xyz[:, None, :] - grp_xyz[None, :, :], axis=2))) >= min_dist:
            kept.extend(grp)
    out_pdb.write_text("\n".join([*header, *kept]) + "\n", encoding="utf-8")
    return out_pdb


def _translate_pdb(src_pdb: Path, dst_pdb: Path, shift: tuple[float, float, float]) -> Path:
    """Write a shifted copy of ``src_pdb`` into ``dst_pdb`` (e.g. clash-free test pose)."""
    dx, dy, dz = shift
    out_lines: list[str] = []
    for ln in src_pdb.read_text(encoding="utf-8").splitlines():
        if ln.startswith(("ATOM  ", "HETATM")):
            x = float(ln[30:38]) + dx
            y = float(ln[38:46]) + dy
            z = float(ln[46:54]) + dz
            out_lines.append(f"{ln[:30]}{x:8.3f}{y:8.3f}{z:8.3f}{ln[54:]}")
        else:
            out_lines.append(ln)
    dst_pdb.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
    return dst_pdb


def _run_qdyn_inp(run_dir: Path, qdyn: Path, inp_name: str, *, seed: int = 12345) -> str:
    inp_path = run_dir / inp_name
    text = inp_path.read_text(encoding="utf-8")
    text = text.replace("T_VAR", "298.15").replace("FEP_VAR", "FEP1.fep").replace("SEED_VAR", str(seed))
    inp_path.write_text(text, encoding="utf-8")
    log_name = inp_name.replace(".inp", ".log")
    proc = subprocess.run(
        [str(qdyn), inp_name],
        cwd=str(run_dir),
        capture_output=True,
        text=True,
        timeout=120,
    )
    out = proc.stdout + proc.stderr
    (run_dir / log_name).write_text(out, encoding="utf-8")
    assert proc.returncode == 0, f"qdyn failed on {run_dir / inp_name}:\n{out[-1500:]}"
    assert "terminated normally" in out.lower(), f"qdyn did not terminate normally in {run_dir / inp_name}"
    return out


# ---------------------------------------------------------------------------
# 1. Registry defaults, CWT (TIP3P & OPC3), and zero legacy FF branching
# ---------------------------------------------------------------------------


def test_qabfe_defaults_come_from_registry_and_no_legacy_branching():
    assert default_forcefield("qabfe") == "AMBER14sb"
    cfg_eq = QABFEConfig()
    cfg_neq = QNEQABFEConfig()
    assert cfg_eq.forcefield == "AMBER14sb"
    assert cfg_neq.forcefield == "AMBER14sb"
    assert cfg_eq.born_dielectric == pytest.approx(get_water_model("TIP3P_JC").dielectric)
    assert cfg_neq.born_dielectric == pytest.approx(get_water_model("TIP3P_JC").dielectric)

    cc_src = Path(cc.__file__).read_text(encoding="utf-8")
    assert "is_amber" not in cc_src
    assert "is_opls" not in cc_src


def test_write_cwt_parameters_tip3p_and_opc3_match_water_models_and_lib_types(tmp_path: Path):
    # (a) OFF230_ff14SB (TIP3P + Joung-Cheatham)
    wm_tip3p = get_water_model("TIP3P")
    res_pos_tip3p = write_cwt_parameters(+1, forcefield="OFF230_ff14SB", output_dir=tmp_path / "tip3p_pos")
    res_neg_tip3p = write_cwt_parameters(-1, forcefield="OFF230_ff14SB")

    assert res_pos_tip3p["water_model"] == "TIP3P_JC"
    assert res_pos_tip3p["water_atom_types"] == ("OW", "HW")
    assert res_pos_tip3p["ion_species"] == "Na+"
    assert res_pos_tip3p["ion_type"] == "CWT_NA"
    assert res_neg_tip3p["ion_species"] == "Cl-"
    assert res_neg_tip3p["ion_type"] == "CWT_CL"
    assert (tmp_path / "tip3p_pos" / "cwt.lib").is_file()
    assert (tmp_path / "tip3p_pos" / "cwt.prm").is_file()

    atoms_tip3p = _parse_cwt_lib_atoms(res_pos_tip3p["lib_text"])
    assert atoms_tip3p == [
        ("O", "OW", pytest.approx(wm_tip3p.q_O, abs=1e-6)),
        ("H1", "HW", pytest.approx(wm_tip3p.q_H, abs=1e-6)),
        ("H2", "HW", pytest.approx(wm_tip3p.q_H, abs=1e-6)),
    ]
    assert abs(sum(q for _, _, q in atoms_tip3p)) < 1e-12

    prm_tip3p = _parse_prm_sections(res_pos_tip3p["prm_text"])
    at_tip3p = {row[0]: [float(x) for x in row[1:]] for row in prm_tip3p["atom_types"]}
    assert at_tip3p["CWT_NA"][0] == pytest.approx(wm_tip3p.ions["Na+"].r_star, abs=1e-6)
    assert at_tip3p["CWT_NA"][2] == pytest.approx(wm_tip3p.ions["Na+"].eps, abs=1e-7)
    assert at_tip3p["OW"][0] == pytest.approx(wm_tip3p.o_lj["r_star"], abs=1e-6)
    assert at_tip3p["OW"][2] == pytest.approx(wm_tip3p.o_lj["eps"], abs=1e-6)

    # (b) OPC3 + ionslm_126_opc3
    wm_opc3 = get_water_model("OPC3")
    res_pos_opc3 = write_cwt_parameters(+1, water_model="OPC3", output_dir=tmp_path / "opc3_pos")
    res_neg_opc3 = write_cwt_parameters(-1, water_model="OPC3")

    assert res_pos_opc3["water_model"] == "OPC3"
    assert res_pos_opc3["water_atom_types"] == ("OW", "HW")
    assert res_pos_opc3["ion_species"] == "Na+"
    assert res_neg_opc3["ion_species"] == "Cl-"
    assert res_pos_opc3["qatoms_per_cwt"][0]["charge_s1"] == pytest.approx(wm_opc3.q_O, abs=1e-9)
    assert res_pos_opc3["qatoms_per_cwt"][1]["charge_s1"] == pytest.approx(wm_opc3.q_H, abs=1e-9)

    atoms_opc3 = _parse_cwt_lib_atoms(res_pos_opc3["lib_text"])
    assert atoms_opc3 == [
        ("O", "OW", pytest.approx(wm_opc3.q_O, abs=1e-6)),
        ("H1", "HW", pytest.approx(wm_opc3.q_H, abs=1e-6)),
        ("H2", "HW", pytest.approx(wm_opc3.q_H, abs=1e-6)),
    ]
    assert abs(sum(q for _, _, q in atoms_opc3)) < 1e-12

    prm_opc3 = _parse_prm_sections(res_pos_opc3["prm_text"])
    at_opc3 = {row[0]: [float(x) for x in row[1:]] for row in prm_opc3["atom_types"]}
    assert at_opc3["CWT_NA"][0] == pytest.approx(wm_opc3.ions["Na+"].r_star, abs=1e-6)
    assert at_opc3["CWT_NA"][2] == pytest.approx(wm_opc3.ions["Na+"].eps, abs=1e-7)
    assert at_opc3["CWT_NA"][5] == pytest.approx(wm_opc3.ions["Na+"].mass, abs=1e-4)
    assert at_opc3["OW"][0] == pytest.approx(wm_opc3.o_lj["r_star"], abs=1e-6)
    assert at_opc3["OW"][2] == pytest.approx(wm_opc3.o_lj["eps"], abs=1e-6)

    prm_opc3_neg = _parse_prm_sections(res_neg_opc3["prm_text"])
    at_opc3_neg = {row[0]: [float(x) for x in row[1:]] for row in prm_opc3_neg["atom_types"]}
    assert at_opc3_neg["CWT_CL"][0] == pytest.approx(wm_opc3.ions["Cl-"].r_star, abs=1e-6)
    assert at_opc3_neg["CWT_CL"][2] == pytest.approx(wm_opc3.ions["Cl-"].eps, abs=1e-7)

    bonds_opc3 = {(row[0], row[1]): float(row[3]) for row in prm_opc3["bonds"]}
    assert bonds_opc3[("HW", "OW")] == pytest.approx(wm_opc3.r_OH, abs=1e-6)
    assert bonds_opc3[("HW", "HW")] == pytest.approx(wm_opc3.r_HH, abs=1e-6)
    angles_opc3 = {(row[0], row[1], row[2]): float(row[4]) for row in prm_opc3["angles"]}
    assert angles_opc3[("HW", "OW", "HW")] == pytest.approx(wm_opc3.angle_HOH, abs=1e-5)

    # Co-ion water leg placement matches WaterModel geometry
    pos_opc3 = build_coion_water_leg_position([0.0, 0.0, 0.0], 15.0, water_model="OPC3")
    o_xyz = np.asarray(pos_opc3["O"])
    h1_xyz = np.asarray(pos_opc3["H1"])
    h2_xyz = np.asarray(pos_opc3["H2"])
    assert np.linalg.norm(h1_xyz - o_xyz) == pytest.approx(wm_opc3.r_OH, abs=1e-6)
    assert np.linalg.norm(h2_xyz - o_xyz) == pytest.approx(wm_opc3.r_OH, abs=1e-6)
    assert np.linalg.norm(h1_xyz - h2_xyz) == pytest.approx(wm_opc3.r_HH, abs=1e-6)

    # (c) CWT oxygen type matches the HOH O type of the selected library
    res_opls = write_cwt_parameters(+1, forcefield="OPLSAAM")
    assert res_opls["water_atom_types"] == ("OT", "HT")

    custom_prefix = tmp_path / "custom_lib"
    custom_prefix.with_suffix(".lib").write_text(
        "{HOH}\n    [atoms]\n         1 O       OX         -0.8340\n"
        "         2 H1      HX          0.4170\n         3 H2      HX          0.4170\n",
        encoding="utf-8",
    )
    custom_prefix.with_suffix(".prm").write_text(
        "[options]\nvdw_rule arithmetic\n",
        encoding="utf-8",
    )
    res_custom = write_cwt_parameters(+1, forcefield=str(custom_prefix))
    assert res_custom["water_atom_types"] == ("OX", "HX")
    assert _parse_cwt_lib_atoms(res_custom["lib_text"])[0][1] == "OX"


# ---------------------------------------------------------------------------
# 2. Born dielectric, [solvent], and run_manifest.json provenance
# ---------------------------------------------------------------------------


def test_born_dielectric_and_manifest_provenance_for_sage_and_opc3(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    # (a) OFF230_ff14SB hydration dry-run using parity_openff230 benzene (carries OFFXML sha256)
    out_sage = tmp_path / "sage_hyd"
    manifest_sage = QABFESetup(
        QABFEConfig(
            ligand_pdb=DATA_DIR / "benzene.pdb",
            ligand_lib=PARITY_LIG_DIR / "benzene.lib",
            ligand_prm=PARITY_LIG_DIR / "benzene.prm",
            out_dir=out_sage,
            mode="hydration",
            forcefield="OFF230_ff14SB",
            charge_mode="none",
            replicates=1,
            smoke=True,
            dry_run=True,
            run_pb=False,
        )
    ).run()
    assert manifest_sage["eps_water"] == pytest.approx(80.0)
    assert manifest_sage["apbs_eps_water"] == pytest.approx(80.0)
    assert manifest_sage["forcefield_id"] == "OFF230_ff14SB"
    assert manifest_sage["offxml_sha256"] == "5b86db685ac42658ef3cb1d4830d42cb9dff2f39100c5f742d1c693ad6e7f36e"

    written_sage = json.loads((out_sage / "run_manifest.json").read_text(encoding="utf-8"))
    assert written_sage["eps_water"] == pytest.approx(80.0)
    assert written_sage["forcefield_id"] == "OFF230_ff14SB"
    assert written_sage["offxml_sha256"] == manifest_sage["offxml_sha256"]

    md_inp_sage = (out_sage / "water" / "1.elec" / "inputfiles" / "md_1000_0000.inp").read_text(encoding="utf-8")
    assert "[solvent]" in md_inp_sage
    assert "born_dielectric           80.00" in md_inp_sage

    # (b) Synthetic in-memory OFF300rc1 registry entry (pointing to existing FF/OFF300rc1.{lib,prm})
    # verifies OPC3 WaterModel.dielectric (78.4) flows into Born, [solvent], and run_manifest.json
    off300_lib = FF_DIR / "OFF300rc1.lib"
    off300_prm = FF_DIR / "OFF300rc1.prm"
    assert off300_lib.is_file() and off300_prm.is_file()
    monkeypatch.setitem(
        FORCEFIELDS,
        "OFF300rc1",
        ForceFieldSpec(
            id="OFF300rc1",
            lib=off300_lib,
            prm=off300_prm,
            water_model="OPC3",
            ion_names={"Na+": "SOD", "Cl-": "CHL", "K+": "POT"},
            ligand_offxml="openff_unconstrained-3.0.0-rc1.offxml",
            charge_method="offxml",
            vdw_rule="arithmetic",
            ligand2_type_rule="prefix_X",
            supports=frozenset({"qligfep", "qresfep", "qabfe", "membrane"}),
            status="candidate",
            scale_14=0.833333,
            coulomb_constant=332.0637,
        ),
    )

    cfg_opc3 = QNEQABFEConfig(
        ligand_pdb=DATA_DIR / "benzylammonium.pdb",
        ligand_lib=DATA_DIR / "benzylammonium.lib",
        ligand_prm=DATA_DIR / "benzylammonium.prm",
        out_dir=tmp_path / "rosemary_neq_hyd",
        mode="hydration",
        forcefield="OFF300rc1",
        charge_mode="coion",
        replicates=1,
        n_switches=1,
        smoke=True,
        dry_run=True,
        run_pb=False,
    )
    assert cfg_opc3.born_dielectric == pytest.approx(78.4)
    manifest_opc3 = QNEQABFESetup(cfg_opc3).run()
    assert manifest_opc3["eps_water"] == pytest.approx(78.4)
    assert manifest_opc3["apbs_eps_water"] == pytest.approx(78.4)
    assert manifest_opc3["forcefield_id"] == "OFF300rc1"
    assert manifest_opc3["offxml_sha256"] == "576d670323deb7c9d5c00a6ff0b98c2fcf433ef6aaf2411b6087ea337cad960d"

    sw_inp = (tmp_path / "rosemary_neq_hyd" / "water" / "forward" / "inputfiles" / "switch.inp").read_text(
        encoding="utf-8"
    )
    assert "born_dielectric           78.40" in sw_inp
    born_parsed = extract_engine_born_params(
        tmp_path / "rosemary_neq_hyd" / "water" / "forward" / "inputfiles" / "switch.inp",
        fallback_radius=25.0,
    )
    assert born_parsed["eps_water"] == pytest.approx(78.4)
    assert analytical_born_sphere(1.0, 25.0, eps_out=78.4) != pytest.approx(
        analytical_born_sphere(1.0, 25.0, eps_out=80.0)
    )


# ---------------------------------------------------------------------------
# 3. GUI v3.1 FF dropdown sourced from registry with status
# ---------------------------------------------------------------------------


def test_gui_qabfe_ff_dropdown_uses_registry_status_and_no_dash_in_service():
    svc_tree = ast.parse(Path(qabfe_service.__file__).read_text(encoding="utf-8"))
    for node in svc_tree.body:
        if isinstance(node, ast.Import):
            assert not any(a.name == "dash" or a.name.startswith("dash.") for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert not (node.module == "dash" or node.module.startswith("dash."))

    opts = qabfe_service.get_qabfe_forcefield_options()
    by_val = {o["value"]: o["label"] for o in opts}
    assert by_val["AMBER14sb"] == "AMBER14sb (production)"
    assert by_val["OFF230_ff14SB"] == "OFF230_ff14SB (production)"
    for ff_id, label in by_val.items():
        spec = get_forcefield(ff_id)
        assert spec.status in label

    if has_dash():
        layout = qabfe_tab.build_qabfe_tab(theme="light", mode="setup")
        stack = [layout]
        ff_dd = None
        while stack:
            cur = stack.pop()
            if getattr(cur, "id", None) == "md3-qabfe-ff":
                ff_dd = cur
                break
            ch = getattr(cur, "children", None)
            if isinstance(ch, (list, tuple)):
                stack.extend(ch)
            elif ch is not None:
                stack.append(ch)
        assert ff_dd is not None
        assert ff_dd.options == opts


# ---------------------------------------------------------------------------
# 4. Live Q6 integration: T4L benzene (eq + NEQ) & benzylammonium (+1, CWT)
# ---------------------------------------------------------------------------


def _run_qabfe_openff_t4l_suite(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    forcefield: str,
    lig_dir: Path,
    expected_eps_water: float,
    expected_offxml_sha256: str,
) -> None:
    """Shared E2E helper: T4L benzene (eq + NEQ) and +1 benzylammonium (co-ion CWT)."""
    spec = get_forcefield(forcefield)
    wm = get_water_model(spec.water_model)
    qdyn = find_q_binary("qdyn")
    q_bin_dir = qdyn.parent
    prot_pdb, apo_wat_pdb = _prepare_t4l_inputs(tmp_path / "t4l_prep", forcefield, monkeypatch)
    # Place benzylammonium at a clash-free pose inside the T4L 25 A sphere (min protein dist 2.52 A)
    bza_pdb = _translate_pdb(lig_dir / "benzylammonium.pdb", tmp_path / "benzylammonium_pose.pdb", (4.0, -10.0, 8.0))
    bza_wat_pdb = _filter_clashing_waters(apo_wat_pdb, bza_pdb, tmp_path / "water_bza.pdb")

    # (a) T4L + benzene Equilibrium ABFE (10 steps per leg, solvate 1 HOH)
    eq_benz_dir = tmp_path / "eq_benzene"
    cfg_eq_benz = QABFEConfig(
        ligand_pdb=lig_dir / "benzene.pdb",
        ligand_lib=lig_dir / "benzene.lib",
        ligand_prm=lig_dir / "benzene.prm",
        protein_pdb=prot_pdb,
        water_pdb=None,
        out_dir=eq_benz_dir,
        mode="abfe",
        forcefield=forcefield,
        charge_mode="none",
        sphere_radius=25.0,
        center=T4L_CENTER,
        cluster="LOCAL",
        q_bin=q_bin_dir,
        replicates=1,
        timestep="1fs",
        smoke=True,
        run_pb=False,
    )
    cfg_eq_benz.eq_steps = 10
    cfg_eq_benz.eq_final_steps = 10
    cfg_eq_benz.prod_steps = 10
    cfg_eq_benz.interval_output = 5
    cfg_eq_benz.interval_energy = 5
    cfg_eq_benz.interval_trajectory = 10
    manifest_eq_benz = QABFESetup(cfg_eq_benz).run()

    assert manifest_eq_benz["forcefield_id"] == forcefield
    assert manifest_eq_benz["eps_water"] == pytest.approx(expected_eps_water)
    assert manifest_eq_benz["offxml_sha256"] == expected_offxml_sha256
    disk_manifest_eq = json.loads((eq_benz_dir / "run_manifest.json").read_text(encoding="utf-8"))
    assert disk_manifest_eq["forcefield_id"] == forcefield
    assert disk_manifest_eq["eps_water"] == pytest.approx(expected_eps_water)
    assert disk_manifest_eq["offxml_sha256"] == expected_offxml_sha256

    for qp_out in eq_benz_dir.rglob("qprep.out"):
        txt = qp_out.read_text(encoding="utf-8", errors="replace")
        assert "Topology successfully generated" in txt
        assert not _check_qprep_missing(txt), f"Missing parameters in {qp_out}"

    for leg_stage in ("water/1.elec", "complex/1.restr"):
        stage_in = eq_benz_dir / leg_stage / "inputfiles"
        leg_top = read_q_topology(stage_in / "dualtop.top")
        assert leg_top.natoms > leg_top.natoms_solute
        assert float(leg_top.charges[leg_top.natoms_solute]) == pytest.approx(wm.q_O, abs=1e-4)

        run_d = eq_benz_dir / leg_stage / "test_10steps"
        run_d.mkdir(parents=True)
        for f in stage_in.glob("*.inp"):
            shutil.copy2(f, run_d / f.name)
        shutil.copy2(stage_in / "dualtop.top", run_d / "dualtop.top")
        shutil.copy2(stage_in / "FEP1.fep", run_d / "FEP1.fep")
        for idx_eq in range(1, 6):
            _run_qdyn_inp(run_d, qdyn, f"eq{idx_eq}.inp")
        _run_qdyn_inp(run_d, qdyn, "md_1000_0000.inp")
        assert (run_d / "md_1000_0000.en").is_file()

    # (b) T4L + benzene NEQ ABFE (10 steps per leg: eq_prod + forward switch)
    neq_benz_dir = tmp_path / "neq_benzene"
    cfg_neq_benz = QNEQABFEConfig(
        ligand_pdb=lig_dir / "benzene.pdb",
        ligand_lib=lig_dir / "benzene.lib",
        ligand_prm=lig_dir / "benzene.prm",
        protein_pdb=prot_pdb,
        water_pdb=None,
        out_dir=neq_benz_dir,
        mode="abfe",
        forcefield=forcefield,
        charge_mode="none",
        sphere_radius=25.0,
        center=T4L_CENTER,
        cluster="LOCAL",
        q_bin=q_bin_dir,
        replicates=1,
        n_switches=1,
        timestep="1fs",
        smoke=True,
        run_pb=False,
    )
    cfg_neq_benz.eq_steps = 10
    cfg_neq_benz.eq_final_steps = 10
    cfg_neq_benz.eq_prod_steps = 10
    cfg_neq_benz.switch_steps = 10
    cfg_neq_benz.work_interval = 5
    cfg_neq_benz.interval_output = 5
    cfg_neq_benz.interval_energy = 5
    cfg_neq_benz.interval_trajectory = 10
    manifest_neq_benz = QNEQABFESetup(cfg_neq_benz).run()
    assert manifest_neq_benz["forcefield_id"] == forcefield
    assert manifest_neq_benz["eps_water"] == pytest.approx(expected_eps_water)
    assert manifest_neq_benz["offxml_sha256"] == expected_offxml_sha256
    disk_manifest_neq = json.loads((neq_benz_dir / "run_manifest.json").read_text(encoding="utf-8"))
    assert disk_manifest_neq["forcefield_id"] == forcefield
    assert disk_manifest_neq["eps_water"] == pytest.approx(expected_eps_water)
    assert disk_manifest_neq["offxml_sha256"] == expected_offxml_sha256

    for qp_out in neq_benz_dir.rglob("qprep.out"):
        txt = qp_out.read_text(encoding="utf-8", errors="replace")
        assert "Topology successfully generated" in txt
        assert not _check_qprep_missing(txt), f"Missing parameters in {qp_out}"

    for eq_rel, sw_rel in (
        ("water/water_coupled_eq", "water/forward"),
        ("complex/holo_eq", "complex/forward"),
    ):
        eq_in = neq_benz_dir / eq_rel / "inputfiles"
        eq_run = neq_benz_dir / eq_rel / "test_10steps"
        eq_run.mkdir(parents=True)
        for f in eq_in.glob("*.inp"):
            shutil.copy2(f, eq_run / f.name)
        shutil.copy2(eq_in / "dualtop.top", eq_run / "dualtop.top")
        shutil.copy2(eq_in / "FEP1.fep", eq_run / "FEP1.fep")
        for idx_eq in range(1, 6):
            _run_qdyn_inp(eq_run, qdyn, f"eq{idx_eq}.inp")
        _run_qdyn_inp(eq_run, qdyn, "eq_prod.inp")

        sw_in = neq_benz_dir / sw_rel / "inputfiles"
        sw_run = neq_benz_dir / sw_rel / "test_10steps"
        sw_run.mkdir(parents=True)
        shutil.copy2(sw_in / "switch.inp", sw_run / "switch.inp")
        shutil.copy2(sw_in / "dualtop.top", sw_run / "dualtop.top")
        shutil.copy2(sw_in / "FEP1.fep", sw_run / "FEP1.fep")
        shutil.copy2(eq_run / "eq_prod.re", sw_run / "start.re")
        _run_qdyn_inp(sw_run, qdyn, "switch.inp")
        assert (sw_run / "neq.work").is_file()

    # (c) T4L + benzylammonium (+1) with co-ion CWT (10 steps per leg, eq)
    eq_bza_dir = tmp_path / "eq_benzylammonium"
    cfg_eq_bza = QABFEConfig(
        ligand_pdb=bza_pdb,
        ligand_lib=lig_dir / "benzylammonium.lib",
        ligand_prm=lig_dir / "benzylammonium.prm",
        protein_pdb=prot_pdb,
        water_pdb=bza_wat_pdb,
        out_dir=eq_bza_dir,
        mode="abfe",
        forcefield=forcefield,
        charge_mode="coion",
        sphere_radius=25.0,
        center=T4L_CENTER,
        cluster="LOCAL",
        q_bin=q_bin_dir,
        replicates=1,
        timestep="1fs",
        smoke=True,
        run_pb=False,
    )
    cfg_eq_bza.eq_steps = 10
    cfg_eq_bza.eq_final_steps = 10
    cfg_eq_bza.prod_steps = 10
    cfg_eq_bza.interval_output = 5
    cfg_eq_bza.interval_energy = 5
    cfg_eq_bza.interval_trajectory = 10
    manifest_eq_bza = QABFESetup(cfg_eq_bza).run()
    assert manifest_eq_bza["charge_mode"] == "coion"
    assert manifest_eq_bza["ligand_charge"] == pytest.approx(1.0, abs=1e-4)
    assert manifest_eq_bza["forcefield_id"] == forcefield
    assert manifest_eq_bza["eps_water"] == pytest.approx(expected_eps_water)
    assert manifest_eq_bza["offxml_sha256"] == expected_offxml_sha256
    assert "complex_coion_water" in manifest_eq_bza
    assert "water_coion_r_ion_A" in manifest_eq_bza

    disk_manifest_bza = json.loads((eq_bza_dir / "run_manifest.json").read_text(encoding="utf-8"))
    assert disk_manifest_bza["forcefield_id"] == forcefield
    assert disk_manifest_bza["eps_water"] == pytest.approx(expected_eps_water)
    assert disk_manifest_bza["offxml_sha256"] == expected_offxml_sha256

    for qp_out in eq_bza_dir.rglob("qprep.out"):
        txt = qp_out.read_text(encoding="utf-8", errors="replace")
        assert "Topology successfully generated" in txt
        assert not _check_qprep_missing(txt), f"Missing parameters in {qp_out}"

    for leg_stage in ("water/1.elec", "complex/2.elec"):
        stage_in = eq_bza_dir / leg_stage / "inputfiles"
        fep_txt = (stage_in / "FEP1.fep").read_text(encoding="utf-8")
        assert "CWT_NA" in fep_txt
        assert f"born_dielectric           {expected_eps_water:.2f}" in (stage_in / "md_1000_0000.inp").read_text(
            encoding="utf-8"
        )
        run_d = eq_bza_dir / leg_stage / "test_10steps"
        run_d.mkdir(parents=True)
        for f in stage_in.glob("*.inp"):
            shutil.copy2(f, run_d / f.name)
        shutil.copy2(stage_in / "dualtop.top", run_d / "dualtop.top")
        shutil.copy2(stage_in / "FEP1.fep", run_d / "FEP1.fep")
        for idx_eq in range(1, 6):
            _run_qdyn_inp(run_d, qdyn, f"eq{idx_eq}.inp")
        _run_qdyn_inp(run_d, qdyn, "md_1000_0000.inp")
        assert (run_d / "md_1000_0000.en").is_file()


@q6_required
def test_qabfe_off230_t4l_benzene_eq_neq_and_benzylammonium_coion_10_steps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    _run_qabfe_openff_t4l_suite(
        tmp_path,
        monkeypatch,
        forcefield="OFF230_ff14SB",
        lig_dir=DATA_DIR,
        expected_eps_water=80.0,
        expected_offxml_sha256="65b926cf38ae4bc2f6f9cac907c3cadba154cc84988dd10ab2c3895aaf2dd995",
    )


@q6_required
@openff_required
def test_qabfe_off300rc1_t4l_benzene_eq_neq_and_benzylammonium_coion_10_steps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """T4L benzene (eq + NEQ) and +1 benzylammonium (OPC3 CWT, eps_water=78.4) on OFF300rc1."""
    spec = get_forcefield("OFF300rc1")
    assert spec.ligand_offxml == "openff_unconstrained-3.0.0-rc1.offxml"
    lig_dir = tmp_path / "rosemary_ligs"
    _prepare_openff_ligands(lig_dir, offxml=spec.ligand_offxml)
    _run_qabfe_openff_t4l_suite(
        tmp_path,
        monkeypatch,
        forcefield="OFF300rc1",
        lig_dir=lig_dir,
        expected_eps_water=78.4,
        expected_offxml_sha256="576d670323deb7c9d5c00a6ff0b98c2fcf433ef6aaf2411b6087ea337cad960d",
    )
