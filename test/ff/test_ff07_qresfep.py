"""QresFEP registry migration, hybrid charge lookup, GUI v3.1, and OFF230_ff14SB T4L tests (FF-07)."""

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
from unittest.mock import MagicMock

import numpy as np
import pytest

from QligFEP.CLI import qprep_cli
from QligFEP.forcefields import get_water_model, registry
from QligFEP.forcefields.parity import _check_qprep_missing, find_q_binary, read_en_records, read_q_topology
from QligFEP.forcefields.registry import ForceFieldSpec, default_forcefield, get_forcefield, list_forcefields
from QligFEP.gui.services import qresfep_service
from QligFEP.gui.tabs.qresfep_tab import build_qresfep_tab
from QligFEP.pdb_utils import read_pdb_to_dataframe
from QligFEP.pipeline import qresfep_setup
from QligFEP.qresfep import QRESFEP_FORCE_FIELD, MutationError, QresFEP
from QligFEP.resfep_setup import residue_center
from QligFEP.settings import settings as q_settings
from QligFEP.settings.settings import BIN, CLUSTER_DICT

ROOT = Path(__file__).resolve().parents[2]
FF_DIR = ROOT / "src" / "QligFEP" / "FF"
DATA_DIR = Path(__file__).resolve().parent / "data"
T4L_PDB = DATA_DIR / "t4l_181l_amber.pdb"
SRC_PKG = ROOT / "src" / "QligFEP"

HARDCODED_FF_RE = re.compile(r"AMBER14sb|OPLS2015|OPLSAAM|OPLS2005|CHARMM36")


def _resolve_q_binary(name: str) -> Path | None:
    try:
        return find_q_binary(name)
    except FileNotFoundError:
        cand = ROOT.parent / "Q" / "src" / "q6" / "bin" / "q6" / name
        return cand if cand.is_file() else None


QPREP_BIN = _resolve_q_binary("qprep")
QDYN_BIN = _resolve_q_binary("qdyn")

qprep_qdyn_required = pytest.mark.skipif(
    QPREP_BIN is None or QDYN_BIN is None or not T4L_PDB.is_file(),
    reason="compiled qprep/qdyn binaries and T4L fixture required",
)


# ---------------------------------------------------------------------------
# Helpers for building public T4L mutant PDBs without PyMOL
# ---------------------------------------------------------------------------


def _extract_residue_lines(pdb_path: Path, resnum: int, chain: str = "A") -> list[str]:
    return [
        line
        for line in pdb_path.read_text(encoding="utf-8").splitlines()
        if line.startswith("ATOM") and line[21] == chain and int(line[22:26]) == resnum
    ]


def _write_ala_mutant_pdb(src_pdb: Path, resnum: int, out_pdb: Path, chain: str = "A") -> None:
    """Construct a geometrically valid ALA residue aligned onto WT N/CA/C/O/CB."""
    lines = _extract_residue_lines(src_pdb, resnum, chain)
    coords = {
        line[12:16].strip(): np.array(
            [float(line[30:38]), float(line[38:46]), float(line[46:54])], dtype=float
        )
        for line in lines
    }
    n = coords["N"]
    ca = coords["CA"]
    cb = coords["CB"]

    # Tetrahedral methyl hydrogens on CB staggered relative to N-CA
    axis = (cb - ca) / np.linalg.norm(cb - ca)
    ref = n - ca
    perp1 = ref - np.dot(ref, axis) * axis
    perp1 /= np.linalg.norm(perp1)
    perp2 = np.cross(axis, perp1)
    cos_t = math.cos(math.radians(109.47))
    sin_t = math.sin(math.radians(109.47))
    r_ch = 1.09

    out_lines: list[str] = []
    keep_names = ("N", "CA", "C", "O", "CB", "H", "HA")
    serial = 1
    for name in keep_names:
        xyz = coords[name]
        elem = name[0]
        field = f" {name:<3}"
        out_lines.append(
            f"ATOM  {serial:5d} {field} ALA {chain}{resnum:4d}    "
            f"{xyz[0]:8.3f}{xyz[1]:8.3f}{xyz[2]:8.3f}  1.00  0.00          {elem:>2s}"
        )
        serial += 1

    for idx, phi_deg in enumerate((60.0, 180.0, 300.0), start=1):
        phi = math.radians(phi_deg)
        # Note: -cos_t points away from CA along the CA->CB bond extension
        direction = -cos_t * axis + sin_t * (math.cos(phi) * perp1 + math.sin(phi) * perp2)
        h_xyz = cb + r_ch * direction
        out_lines.append(
            f"ATOM  {serial:5d}  HB{idx} ALA {chain}{resnum:4d}    "
            f"{h_xyz[0]:8.3f}{h_xyz[1]:8.3f}{h_xyz[2]:8.3f}  1.00  0.00           H"
        )
        serial += 1

    out_pdb.write_text("\n".join(out_lines) + "\nEND\n", encoding="utf-8")


def _write_tyr_to_phe_mutant_pdb(src_pdb: Path, resnum: int, out_pdb: Path, chain: str = "A") -> None:
    """Construct a PHE residue from a TYR crystal residue by replacing OH/HH with HZ."""
    lines = _extract_residue_lines(src_pdb, resnum, chain)
    coords: dict[str, np.ndarray] = {}
    out_lines: list[str] = []
    serial = 1
    for line in lines:
        name = line[12:16].strip()
        xyz = np.array([float(line[30:38]), float(line[38:46]), float(line[46:54])], dtype=float)
        coords[name] = xyz
        if name in ("OH", "HH"):
            continue
        field = name if len(name) == 4 else f" {name:<3}"
        elem = line[76:78].strip() or name[0]
        out_lines.append(
            f"ATOM  {serial:5d} {field} PHE {chain}{resnum:4d}    "
            f"{xyz[0]:8.3f}{xyz[1]:8.3f}{xyz[2]:8.3f}  1.00  0.00          {elem:>2s}"
        )
        serial += 1

    hz_dir = coords["CZ"] - coords["CG"]
    hz_dir /= np.linalg.norm(hz_dir)
    hz_xyz = coords["CZ"] + 1.08 * hz_dir
    out_lines.append(
        f"ATOM  {serial:5d}  HZ  PHE {chain}{resnum:4d}    "
        f"{hz_xyz[0]:8.3f}{hz_xyz[1]:8.3f}{hz_xyz[2]:8.3f}  1.00  0.00           H"
    )
    out_pdb.write_text("\n".join(out_lines) + "\nEND\n", encoding="utf-8")


def _hybrid_endpoint_charges(run: QresFEP) -> tuple[float, float]:
    """Return (WT endpoint net charge, mutant endpoint net charge) of the hybrid residue."""
    start_q = 0.0
    end_q = 0.0
    for entry in run.merged_lib["[atoms]"]:
        tokens = entry.split()
        name, charge = tokens[1], tokens[3]
        s1 = run._charge_pair(name, charge, True)
        s2 = run._charge_pair(name, charge, False)
        # Verify stage 1 -> stage 2 continuity at the intermediate endpoint
        assert float(s1[1]) == pytest.approx(float(s2[0]), abs=1e-6), name
        start_q += float(s1[0])
        end_q += float(s2[1])
    return start_q, end_q


# ---------------------------------------------------------------------------
# 1. Registry support, ForceFieldSpec wiring, D4 default, and hybrid lookups
# ---------------------------------------------------------------------------


def test_qresfep_default_is_oplsaam_and_support_uses_spec_supports(tmp_path: Path, monkeypatch):
    # Decision D4: OPLSAAM remains QresFEP default until FF-11c passes
    assert default_forcefield("qresfep") == "OPLSAAM"
    assert QRESFEP_FORCE_FIELD == "OPLSAAM"
    assert "OFF230_ff14SB" in list_forcefields("qresfep")

    for unsupported in ("OPLS2015", "OPLS2005", "CHARMM36", "DOES_NOT_EXIST"):
        with pytest.raises(MutationError, match="QresFEP supports"):
            QresFEP(
                mutation="LEU39ALA",
                chain="A",
                system="protein",
                force_field=unsupported,
                cluster="ILF_SERIAL",
                workdir=tmp_path,
            )

    # Custom ForceFieldSpec with supports={"qresfep"}, custom caps, chloride, and dummy type
    custom_lib = tmp_path / "CUSTOMFF.lib"
    custom_prm = tmp_path / "CUSTOMFF.prm"
    shutil.copy(FF_DIR / "OFF230_ff14SB.lib", custom_lib)
    shutil.copy(FF_DIR / "OFF230_ff14SB.prm", custom_prm)
    custom_spec = ForceFieldSpec(
        id="CUSTOMFF",
        lib=custom_lib,
        prm=custom_prm,
        water_model="TIP3P",
        ion_names={"Na+": "NAX", "Cl-": "CLX"},
        vdw_rule="arithmetic",
        supports=frozenset({"qresfep"}),
        qresfep_caps={
            "ACE": ("ACE", {"HH31": "H1", "HH32": "H2", "HH33": "H3"}),
            "NMA": ("NME", {"CA": "C", "HA1": "H1", "HA2": "H2", "HA3": "H3"}),
        },
        dummy_type=("DUX", "0.0000", "0.0000", "0.0000", "0.0000", "1.0080"),
        switch_atoms=False,
    )
    patched = dict(registry.FORCEFIELDS)
    patched["CUSTOMFF"] = custom_spec
    monkeypatch.setattr(registry, "FORCEFIELDS", patched)
    orig_get_ff = registry.get_forcefield
    monkeypatch.setattr(
        "QligFEP.qresfep.get_forcefield",
        lambda ff_id: custom_spec if ff_id == "CUSTOMFF" else orig_get_ff(ff_id),
    )

    run = QresFEP(
        mutation="LYS43ALA",
        chain="A",
        system="tripeptide",
        force_field="CUSTOMFF",
        cluster="ILF_SERIAL",
        workdir=tmp_path,
    )
    run.inputfiles.mkdir(parents=True)
    run.write_hybrid_lib()
    run.pdb = {1: []}
    run.q_position = 1
    run.atom_ids = {}
    fep1 = run._render_fep_file(True, ["CX  1.908  0.0  0.1094  1.908  0.0547  12.01\n"])
    assert "DUX" in fep1.split("[atom_types]")[1].split("[change_atoms]")[0]
    assert "DUX" in fep1.split("[change_atoms]")[1].split("[softcore]")[0]

    # Chloride ion comes from spec.ion_names["Cl-"]
    run.prep = SimpleNamespace(total_charge=-1)
    run.radius = 25.0
    run.center = [0.0, 0.0, 0.0]
    ions_pdb = tmp_path / "ions.pdb"
    with open(ions_pdb, "w") as fh:
        n_ions = run._append_counter_ions(fh, 10)
    assert n_ions == 2
    assert "CLX CLX" in ions_pdb.read_text()


@pytest.mark.parametrize("ff_id", ["AMBER14sb", "OFF230_ff14SB", "OFF300rc1"])
@pytest.mark.parametrize(
    "mutation,expected_charges",
    [
        ("SER1ALA", (0.0, 0.0)),
        ("GLY1ALA", (0.0, 0.0)),
        ("ALA1GLY", (0.0, 0.0)),
        ("LYS1ALA", (1.0, 0.0)),
        ("ASP1ALA", (-1.0, 0.0)),
        ("ALA1ASP", (0.0, -1.0)),
    ],
)
def test_hybrid_backbone_and_gly_charge_lookups(
    tmp_path: Path, monkeypatch, ff_id: str, mutation: str, expected_charges: tuple[float, float]
):
    """Per-residue backbone and Gly CA/HA charge lookups preserve exact endpoint charges."""
    if ff_id == "OFF300rc1":
        rosemary_lib = FF_DIR / "OFF300rc1.lib"
        rosemary_prm = FF_DIR / "OFF300rc1.prm"
        if not rosemary_lib.is_file():
            pytest.skip("OFF300rc1.lib not present")
        patched = dict(registry.FORCEFIELDS)
        patched["OFF300rc1"] = ForceFieldSpec(
            id="OFF300rc1",
            lib=rosemary_lib,
            prm=rosemary_prm,
            water_model="OPC3",
            ion_names={"Na+": "SOD", "Cl-": "CHL"},
            vdw_rule="arithmetic",
            supports=frozenset({"qresfep"}),
            qresfep_caps={
                "ACE": ("ACE", {"HH31": "H1", "HH32": "H2", "HH33": "H3"}),
                "NMA": ("NME", {"CA": "C", "HA1": "H1", "HA2": "H2", "HA3": "H3"}),
            },
            switch_atoms=False,
        )
        monkeypatch.setattr(registry, "FORCEFIELDS", patched)

    work = tmp_path / ff_id / mutation
    run = QresFEP(
        mutation=mutation,
        chain="A",
        system="protein",
        force_field=ff_id,
        cluster="ILF_SERIAL",
        workdir=work,
    )
    run.inputfiles.mkdir(parents=True)
    run.write_hybrid_lib()

    assert set(run.backbone_charges) == set(run.backbone)
    if mutation == "SER1ALA":
        # Verify per-residue backbone charges differ and are captured
        assert run.backbone_charges["CA"][0] != run.backbone_charges["CA"][1]
    if mutation == "GLY1ALA":
        assert "HA" not in run.backbone
        assert any(ln.split()[1] == "ha" for ln in run.merged_lib["[atoms]"])
    if mutation == "ALA1GLY":
        assert "HA" not in run.backbone
        assert any(ln.split()[1] == "ha2" for ln in run.merged_lib["[atoms]"])
        assert any(ln.split()[1] == "ha3" for ln in run.merged_lib["[atoms]"])

    wt_q, mut_q = _hybrid_endpoint_charges(run)
    if run.from_gly:
        # Swapped stages: stage 1 = mutant -> discharged, stage 2 = discharged -> GLY
        assert wt_q == pytest.approx(expected_charges[1], abs=1e-4)
        assert mut_q == pytest.approx(expected_charges[0], abs=1e-4)
    else:
        assert wt_q == pytest.approx(expected_charges[0], abs=1e-4)
        assert mut_q == pytest.approx(expected_charges[1], abs=1e-4)


def test_qresfep_setup_pipeline_respects_registry_and_d4(tmp_path: Path):
    args_default = qresfep_setup.parse_args(
        ["--system", "s.pdb", "--mutations", "L39A", "--chain", "A", "-c", "ILF_SERIAL", "--out", str(tmp_path)]
    )
    assert args_default.ff == "OPLSAAM"

    args_off = qresfep_setup.parse_args(
        [
            "--system", "s.pdb", "--mutations", "L39A", "--chain", "A",
            "--ff", "OFF230_ff14SB", "-c", "ILF_SERIAL", "--out", str(tmp_path),
        ]
    )
    assert args_off.ff == "OFF230_ff14SB"

    with pytest.raises(SystemExit):
        qresfep_setup.parse_args(
            [
                "--system", "s.pdb", "--mutations", "L39A", "--chain", "A",
                "--ff", "OPLS2015", "-c", "ILF_SERIAL", "--out", str(tmp_path),
            ]
        )

    # Programmatic setup() call rejects ffld for arithmetic OFF230_ff14SB and non-qresfep FFs
    args_off.ligand_params = "ffld"
    args_off.mutations_file = None
    args_off.system_q = None
    args_off.ligands = "lig.sdf"
    args_off.dry_run = True
    with pytest.raises(ValueError, match="OPLS parameters"):
        qresfep_setup.setup(args_off)

    args_bad_ff = SimpleNamespace(**vars(args_off))
    args_bad_ff.ff = "OPLS2015"
    with pytest.raises(ValueError, match="does not support qresfep"):
        qresfep_setup.setup(args_bad_ff)


# ---------------------------------------------------------------------------
# 2. GUI v3.1: FF dropdown sourced from registry with status, no hardcoded FFs
# ---------------------------------------------------------------------------


def test_qresfep_gui_ff_dropdown_uses_registry_with_status(monkeypatch, tmp_path: Path):
    # Zero top-level dash imports in qresfep_service.py
    svc_path = SRC_PKG / "gui" / "services" / "qresfep_service.py"
    tree = ast.parse(svc_path.read_text(encoding="utf-8"), filename=str(svc_path))
    for node in tree.body:
        if isinstance(node, ast.Import):
            assert not any(a.name == "dash" or a.name.startswith("dash.") for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert not (node.module == "dash" or node.module.startswith("dash."))

    # Zero hardcoded FF names in QresFEP files
    for rel in (
        "qresfep.py",
        "pipeline/qresfep_setup.py",
        "gui/services/qresfep_service.py",
        "gui/tabs/qresfep_tab.py",
    ):
        txt = (SRC_PKG / rel).read_text(encoding="utf-8")
        assert not HARDCODED_FF_RE.search(txt), f"Hardcoded FF name found in {rel}"

    opts = qresfep_service.qresfep_forcefield_options()
    by_val = {o["value"]: o["label"] for o in opts}
    for ff_id in list_forcefields("qresfep"):
        spec = get_forcefield(ff_id)
        assert ff_id in by_val
        assert spec.status in by_val[ff_id]
    assert opts[0]["value"] == "OPLSAAM"

    # Verify qresfep-ff dropdown in build_qresfep_tab uses those status-tagged options
    class _DummyComp:
        def __init__(self, *args, **kwargs):
            self.children = kwargs.get("children", args[0] if args else None)
            for k, v in kwargs.items():
                setattr(self, k, v)

    class _DummyMod:
        def __getattr__(self, _name):
            return _DummyComp

    fake_dash = MagicMock()
    fake_dash.html = _DummyMod()
    fake_dash.dcc = _DummyMod()
    monkeypatch.setitem(sys.modules, "dash", fake_dash)
    monkeypatch.setitem(sys.modules, "dash_bootstrap_components", None)
    monkeypatch.setitem(sys.modules, "dash_molstar", None)

    tab = build_qresfep_tab(theme="light", mode="setup")
    found_dd = None
    stack = [tab]
    while stack:
        cur = stack.pop()
        if cur is None:
            continue
        if getattr(cur, "id", None) == "qresfep-ff":
            found_dd = cur
            break
        children = getattr(cur, "children", None)
        if isinstance(children, (list, tuple)):
            stack.extend(children)
        elif children is not None:
            stack.append(children)

    assert found_dd is not None
    assert found_dd.options == opts
    assert found_dd.value == "OPLSAAM"

    # Service plan validation accepts OFF230_ff14SB
    pdb = tmp_path / "mini.pdb"
    pdb.write_text(
        "ATOM      1  CA  LEU A  39       0.000   0.000   0.000  1.00  0.00           C\nEND\n",
        encoding="utf-8",
    )
    plan = qresfep_service.validate_qresfep_setup_plan(
        structure_path=pdb,
        mutations=["LEU39ALA"],
        chain="A",
        force_field="OFF230_ff14SB",
        workdir=tmp_path / "run",
    )
    assert plan["ok"] is True
    assert "-FF OFF230_ff14SB" in plan["cli_command"]


# ---------------------------------------------------------------------------
# 3. End-to-end T4L OFF230_ff14SB: 3 mutations × 2 legs + qprep + 10-step qdyn
# ---------------------------------------------------------------------------


def _run_short_qdyn_stage(inp_dir: Path, stage_idx: int) -> None:
    """Run shortened eq1..eq5 if needed, then 10 steps of FEP{stage_idx} with qdyn."""
    assert QDYN_BIN is not None
    eq5_re = inp_dir / "eq5.re"
    if not eq5_re.exists():
        for eq_name in ("eq1", "eq2", "eq3", "eq4", "eq5"):
            eq_txt = re.sub(r"steps\s+\d+", "steps                     20", (inp_dir / f"{eq_name}.inp").read_text())
            eq_txt = eq_txt.replace("SEED_VAR", "42").replace("FEP_VAR", "FEP1.fep").replace("T_VAR", "298")
            short_inp = f"{eq_name}_short.inp"
            (inp_dir / short_inp).write_text(eq_txt)
            r_eq = subprocess.run([str(QDYN_BIN), short_inp], cwd=inp_dir, capture_output=True, text=True)
            assert r_eq.returncode == 0 and "terminated normally" in r_eq.stdout, (
                f"{eq_name} failed:\n{r_eq.stdout[-800:]}"
            )

    md_inp = inp_dir / f"md_{stage_idx}_0500_0500.inp"
    if not md_inp.is_file():
        md_inp = sorted(inp_dir.glob(f"md_{stage_idx}_*.inp"))[0]
    md_txt = md_inp.read_text()
    md_txt = re.sub(r"steps\s+\d+", "steps                     10", md_txt)
    md_txt = re.sub(r"(?m)^energy\s+\d+", "energy                    5", md_txt)
    md_txt = md_txt.replace("FEP_VAR", f"FEP{stage_idx}.fep").replace("T_VAR", "298")
    md_txt = re.sub(r"restart\s+\S+\.re", "restart                   eq5.re", md_txt)
    test_inp = f"test_fep{stage_idx}_10.inp"
    (inp_dir / test_inp).write_text(md_txt)

    r_md = subprocess.run([str(QDYN_BIN), test_inp], cwd=inp_dir, capture_output=True, text=True)
    assert r_md.returncode == 0 and "terminated normally" in r_md.stdout, r_md.stdout[-800:]

    en_name = f"{md_inp.stem}.en"
    en_path = inp_dir / en_name
    assert en_path.is_file() and en_path.stat().st_size > 0
    records = read_en_records(en_path, nstates=2)
    assert np.all(np.isfinite(records["total"]))


def _run_t4l_openff_qresfep_both_legs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    ff_id: str,
    mutation: str,
    pos: int,
    kind: str,
    expected_ions: int,
) -> None:
    """Shared E2E helper: T4L mutation in protein & tripeptide legs with qprep + 10-step qdyn."""
    assert QPREP_BIN is not None
    spec = get_forcefield(ff_id)
    wm = get_water_model(spec.water_model)

    monkeypatch.setitem(q_settings.CONFIGS, "QPREP", str(QPREP_BIN))
    monkeypatch.setitem(q_settings.CONFIGS, "BIN", str(QPREP_BIN.parent))
    ilf_cfg = dict(CLUSTER_DICT["ILF_SERIAL"])
    ilf_cfg["QPREP"] = str(QPREP_BIN)
    monkeypatch.setitem(CLUSTER_DICT, "ILF_SERIAL", ilf_cfg)

    df = read_pdb_to_dataframe(str(T4L_PDB))
    ctr = residue_center(df, pos, "A")

    prep_dir = tmp_path / "prep"
    prep_dir.mkdir()
    shutil.copy(T4L_PDB, prep_dir / "t4l.pdb")
    mutant_name = f"{mutation[-3:]}{pos}.pdb"
    if kind in ("ala_scan", "charge_changing"):
        _write_ala_mutant_pdb(T4L_PDB, pos, prep_dir / mutant_name)
    else:
        _write_tyr_to_phe_mutant_pdb(T4L_PDB, pos, prep_dir / mutant_name)

    orig_cwd = os.getcwd()
    orig_argv = list(sys.argv)
    try:
        os.chdir(prep_dir)
        sys.argv = [
            "qprep_prot",
            "-i", "t4l.pdb",
            "-FF", ff_id,
            "-r", "25",
            "-sp", "2.5",
            "-sbc", "0",
            "-cog", *(f"{c:.3f}" for c in ctr),
        ]
        qprep_cli.main_exe()
    finally:
        sys.argv = orig_argv
        os.chdir(orig_cwd)

    assert not _check_qprep_missing((prep_dir / "qprep.out").read_text())

    for leg in ("protein", "tripeptide"):
        leg_dir = tmp_path / leg
        leg_dir.mkdir()
        for fn in ("protein_processed.pdb", "water.pdb", "prep.json", mutant_name):
            shutil.copy(prep_dir / fn, leg_dir / fn)

        run = QresFEP(
            mutation=mutation,
            chain="A",
            system=leg,
            force_field=ff_id,
            cluster="ILF_SERIAL",
            windows=3,
            sampling="linear",
            eq5_steps=10,
            production_steps=10,
            replicates=1,
            seeds=[42],
            write_trajectories=False,
            workdir=leg_dir,
        )
        fep_dir = run.run()
        inp_dir = fep_dir / "inputfiles"

        qprep_out = (inp_dir / "qprep.out").read_text()
        assert "Molecular topology read successfully." in qprep_out
        assert _check_qprep_missing(qprep_out) == ()
        assert "ERROR" not in qprep_out

        merged_prm = (inp_dir / f"{ff_id}_merged.prm").read_text()
        assert "coulomb_constant               332.0637" in merged_prm
        assert "scale_14                       0.833333" in merged_prm

        top = read_q_topology(inp_dir / "dualtop.top")
        assert top.natoms > top.natoms_solute
        assert float(top.charges[top.natoms_solute]) == pytest.approx(wm.q_O, abs=1e-4)
        assert float(top.charges[top.natoms_solute + 1]) == pytest.approx(wm.q_H, abs=1e-4)

        if leg == "tripeptide":
            complex_txt = (inp_dir / "complex.pdb").read_text()
            assert run.counter_ions == expected_ions
            chl_res = spec.ion_names["Cl-"]
            if expected_ions:
                assert f"{chl_res} {chl_res}" in complex_txt
                assert "[wall_restraints]" in (inp_dir / "eq1.inp").read_text()
            else:
                assert f"{chl_res} {chl_res}" not in complex_txt

        for stage_idx in (1, 2):
            fep_txt = (inp_dir / f"FEP{stage_idx}.fep").read_text()
            assert "DUM" in fep_txt
            _run_short_qdyn_stage(inp_dir, stage_idx)


@qprep_qdyn_required
@pytest.mark.parametrize(
    "mutation,pos,kind,expected_ions",
    [
        ("LEU39ALA", 39, "ala_scan", 0),
        ("TYR25PHE", 25, "non_ala", 0),
        ("LYS43ALA", 43, "charge_changing", 2),
    ],
)
def test_t4l_off230_ff14sb_both_legs_qprep_and_10step_qdyn(
    tmp_path: Path, monkeypatch, mutation: str, pos: int, kind: str, expected_ions: int
):
    """Set up T4L Ala-scan, non-Ala, and charge-changing mutations with OFF230_ff14SB in both legs."""
    _run_t4l_openff_qresfep_both_legs(
        tmp_path, monkeypatch, "OFF230_ff14SB", mutation, pos, kind, expected_ions
    )


@qprep_qdyn_required
@pytest.mark.parametrize(
    "mutation,pos,kind,expected_ions",
    [
        ("LEU39ALA", 39, "ala_scan", 0),
        ("TYR25PHE", 25, "non_ala", 0),
        ("LYS43ALA", 43, "charge_changing", 2),
    ],
)
def test_t4l_off300rc1_both_legs_qprep_and_10step_qdyn(
    tmp_path: Path, monkeypatch, mutation: str, pos: int, kind: str, expected_ions: int
):
    """Set up T4L Ala-scan, non-Ala, and charge-changing mutations with OFF300rc1 (+ OPC3) in both legs."""
    _run_t4l_openff_qresfep_both_legs(
        tmp_path, monkeypatch, "OFF300rc1", mutation, pos, kind, expected_ions
    )
