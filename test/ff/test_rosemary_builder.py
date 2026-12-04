"""Tests for OpenFF Rosemary (``OFF300rc1``) residue-template + POPC generator (FF-09)."""

from __future__ import annotations

import importlib.util
import os
import re
import subprocess
import sys
import tempfile
from collections import defaultdict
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
        def approx(val: float, abs: float = 1e-6) -> Any:
            class _Approx:
                def __eq__(self, other: object) -> bool:
                    return isinstance(other, (int, float)) and builtins_abs(other - val) <= abs

            builtins_abs = __builtins__["abs"] if isinstance(__builtins__, dict) else getattr(__builtins__, "abs")
            return _Approx()

        @staticmethod
        def raises(exc: type[BaseException]) -> Any:
            class _Raises:
                def __enter__(self) -> None:
                    return None

                def __exit__(self, exc_type: type[BaseException] | None, _val: object, _tb: object) -> bool:
                    if exc_type is None:
                        raise AssertionError(f"Expected {exc.__name__} to be raised")
                    return issubclass(exc_type, exc)

            return _Raises()

    pytest = _FallbackPytest()  # type: ignore[assignment]
else:
    pytestmark = pytest.mark.filterwarnings(
        "ignore:Unknown pytest\\.mark\\.openff:pytest.PytestUnknownMarkWarning"
    )

try:
    import loguru as _loguru  # noqa: F401
except ModuleNotFoundError:
    import logging as _logging
    import types as _types

    class _LoguruShim:
        def __init__(self) -> None:
            self._log = _logging.getLogger("QligFEP")

        def remove(self, *_args: object, **_kwargs: object) -> None:
            return None

        def add(self, *_args: object, **_kwargs: object) -> int:
            return 0

        def __getattr__(self, name: str) -> object:
            return getattr(self._log, name)

    _stub = _types.ModuleType("loguru")
    _stub.logger = _LoguruShim()  # type: ignore[attr-defined]
    sys.modules["loguru"] = _stub

from QligFEP.forcefields.protein_templates import (
    ChargedResidueTemplate,
    ResidueDefinition,
    enforce_charge_group_neutrality,
    load_amber14sb_residue_definitions,
    optimize_popc_charge_groups,
    spread_residual_uniformly,
)
from QligFEP.forcefields.typing import (
    Q_MAX_SHRT,
    Q_MAX_TOR_TERMS,
    RESERVED_OPC3_TYPE_NAMES,
    TYPE_NAME_REGEX,
    RefinementReport,
    RosemaryTypedLibrary,
    encode_rosemary_type_name,
    refine_atom_types,
)
from QligFEP.settings.settings import BIN

ROOT = Path(__file__).resolve().parents[2]
FF_DIR = ROOT / "src" / "QligFEP" / "FF"
OFF300_LIB = FF_DIR / "OFF300rc1.lib"
OFF300_PRM = FF_DIR / "OFF300rc1.prm"
OPC3_LIB = FF_DIR / "fragments" / "opc3.lib"
OPC3_PRM = FF_DIR / "fragments" / "opc3.prm"
AMBER_LIB = FF_DIR / "AMBER14sb.lib"
FLANKS_DIR = ROOT / "src" / "QligFEP" / "INPUTS" / "tripeptide_templates"
BUILD_SCRIPT = ROOT / "scripts" / "build_rosemary_library.py"

QPREP = Path(os.environ.get("QPREP", str(BIN / "qprep")))
if not QPREP.is_file():
    _fallback_qprep = ROOT.parent / "Q" / "src" / "q6" / "bin" / "q6" / "qprep"
    if _fallback_qprep.is_file():
        QPREP = _fallback_qprep

qprep_required = pytest.mark.skipif(not QPREP.is_file(), reason="qprep binary not found")

try:
    import openff.interchange  # noqa: F401
    import openff.toolkit  # noqa: F401

    HAS_OPENFF = True
except ImportError:
    HAS_OPENFF = False


def _parse_lib_residues(lib_text: str) -> dict[str, dict[str, object]]:
    residues: dict[str, dict[str, object]] = {}
    cur: str | None = None
    section: str | None = None
    for raw in lib_text.splitlines():
        line = raw.strip()
        if not line or line.startswith("*"):
            continue
        m = re.match(r"^\{([^}]+)\}", line)
        if m:
            cur = m.group(1).strip()
            residues[cur] = {
                "atoms": [],
                "bonds": [],
                "impropers": [],
                "charge_groups": [],
                "connections": [],
                "info": {},
            }
            section = None
            continue
        if cur is None:
            continue
        sec = re.match(r"^\[([^]]+)\]", line)
        if sec:
            section = sec.group(1).strip().lower()
            continue
        content = line.split("!", 1)[0].strip()
        if not content or section is None:
            continue
        parts = content.split()
        if section == "atoms" and len(parts) >= 4:
            residues[cur]["atoms"].append((parts[1], parts[2], float(parts[3])))  # type: ignore[union-attr]
        elif section == "bonds" and len(parts) >= 2:
            residues[cur]["bonds"].append((parts[0], parts[1]))  # type: ignore[union-attr]
        elif section == "impropers" and len(parts) >= 4:
            residues[cur]["impropers"].append(tuple(parts[:4]))  # type: ignore[union-attr]
        elif section == "charge_groups":
            residues[cur]["charge_groups"].append(tuple(parts))  # type: ignore[union-attr]
        elif section == "connections":
            residues[cur]["connections"].append(tuple(parts))  # type: ignore[union-attr]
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
            cur = sec.group(1).strip().lower()
            sections[cur] = []
            continue
        if cur is None:
            continue
        content = line.split("!", 1)[0].strip()
        if content:
            sections[cur].append(content)
    return sections


def _run_qprep_topology(pdb_path: Path, extra_cmds: str = "") -> str:
    with tempfile.TemporaryDirectory() as td:
        top_out = Path(td) / "out.top"
        inp = (
            f"rl {OFF300_LIB}\n"
            f"rprm {OFF300_PRM}\n"
            f"rp {pdb_path}\n"
            f"{extra_cmds}"
            "boundary sphere 0 0 0 1000\n"
            f"mt {top_out}\n"
            f"wt {top_out}\n"
            "q\n"
        )
        proc = subprocess.run([str(QPREP)], input=inp, text=True, capture_output=True, check=False)
        bad = [
            line
            for line in proc.stdout.splitlines()
            if any(tok in line for tok in ("ERROR", "Missing", "missing", "not found"))
        ]
        if proc.returncode != 0 or "Topology successfully generated." not in proc.stdout or bad:
            raise AssertionError(
                f"qprep failed for {pdb_path.name} (rc={proc.returncode}):\n"
                + "\n".join(bad)
                + "\n"
                + proc.stdout[-1500:]
            )
        return proc.stdout


def test_off300rc1_files_exist_provenance_options_and_markers():
    assert OFF300_LIB.is_file()
    assert OFF300_PRM.is_file()

    lib_text = OFF300_LIB.read_text(encoding="utf-8")
    prm_text = OFF300_PRM.read_text(encoding="utf-8")

    for text in (lib_text, prm_text):
        assert "QligFEP provenance" in text
        assert "scripts/build_rosemary_library.py" in text
        assert "openff_unconstrained-3.0.0-rc1.offxml" in text
        assert "OFFXML_SHA256" in text
        assert "openff-gnn-am1bcc-1.0.0.pt" in text

    secs = _parse_prm_sections(prm_text)
    opts = {line.split()[0]: line.split(None, 1)[1] for line in secs["options"]}
    assert opts["name"] == "Q-OpenFF300rc1"
    assert opts["type"] == "AMBER"
    assert opts["vdw_rule"] == "arithmetic"
    assert opts["scale_14"] == "0.833333"
    assert opts["coulomb_constant"] == "332.0637"
    assert opts["switch_atoms"] == "off"
    assert opts["improper_potential"] == "periodic"
    assert opts["improper_definition"] == "explicit"

    for marker in (
        "! Ligand vdW parameters",
        "! End ligand vdW parameters",
        "! Ligand bond parameters",
        "! End ligand bond parameters",
        "! Ligand angle parameters",
        "! End ligand angle parameters",
        "! Ligand torsion parameters",
        "! End ligand torsion parameters",
        "! Ligand improper parameters",
        "! End ligand improper parameters",
    ):
        assert marker in prm_text


def test_off300rc1_covers_all_protein_popc_and_opc3_residues_with_exact_integer_charges():
    amber_defs = load_amber14sb_residue_definitions(AMBER_LIB)
    rosemary_res = _parse_lib_residues(OFF300_LIB.read_text(encoding="utf-8"))
    opc3_res = _parse_lib_residues(OPC3_LIB.read_text(encoding="utf-8"))

    # All protein + POPC residues from AMBER14sb.lib plus HOH, CWT, 9 monovalent OPC3 ions, and 3 divalent ions
    divalent_ions = {"MAG", "CAL", "ZIN"}
    assert set(amber_defs.keys()).issubset(rosemary_res.keys())
    assert set(opc3_res.keys()).issubset(rosemary_res.keys())
    assert divalent_ions.issubset(rosemary_res.keys())
    assert set(rosemary_res.keys()) == set(amber_defs.keys()) | set(opc3_res.keys()) | divalent_ions

    for resname, defn in amber_defs.items():
        entry = rosemary_res[resname]
        atoms = entry["atoms"]
        assert tuple(a[0] for a in atoms) == defn.atom_names  # type: ignore[index]
        assert tuple(entry["bonds"]) == defn.bonds  # type: ignore[arg-type]
        q_sum = sum(a[2] for a in atoms)  # type: ignore[index]
        assert q_sum == pytest.approx(defn.net_charge, abs=1e-6), f"{resname}: {q_sum} != {defn.net_charge}"
        # Trefoil impropers must always come in multiples of 3 lines with central atom repeated.
        imps = entry["impropers"]
        assert len(imps) % 3 == 0  # type: ignore[arg-type]
        for idx in range(0, len(imps), 3):  # type: ignore[arg-type]
            tri = imps[idx : idx + 3]  # type: ignore[index]
            assert tri[0][0] == tri[1][0] == tri[2][0]

    # CHYP C-terminal carboxylate improper must reference OXT (not +N typo from AMBER14sb.lib)
    chyp_imps = rosemary_res["CHYP"]["impropers"]  # type: ignore[index]
    assert any(set(line) == {"C", "CA", "O", "OXT"} for line in chyp_imps)
    assert not any("+N" in line for line in chyp_imps)


def test_off300rc1_includes_opc3_divalent_ions():
    """Verify FF-05 divalent ions (MAG, CAL, ZIN from opc3-1.0.1.offxml) are present in OFF300rc1.{lib,prm}."""
    expected_vdw = {
        "MAG": (1.363000, 0.01055378, 24.305060),
        "CAL": (1.628000, 0.09399072, 40.078400),
        "ZIN": (1.280000, 0.00374505, 65.409400),
    }
    rosemary_res = _parse_lib_residues(OFF300_LIB.read_text(encoding="utf-8"))
    prm_secs = _parse_prm_sections(OFF300_PRM.read_text(encoding="utf-8"))
    prm_by_type = {line.split()[0]: line.split() for line in prm_secs["atom_types"]}

    for resname, (exp_rstar, exp_eps, exp_mass) in expected_vdw.items():
        assert resname in rosemary_res, f"Missing {resname} from OFF300rc1.lib"
        atoms = rosemary_res[resname]["atoms"]  # type: ignore[index]
        assert atoms == [(resname, resname, pytest.approx(2.0, abs=1e-6))]
        assert [tuple(g) for g in rosemary_res[resname]["charge_groups"]] == [(resname,)]  # type: ignore[index]

        assert resname in prm_by_type, f"Missing {resname} from OFF300rc1.prm"
        toks = prm_by_type[resname]
        assert float(toks[1]) == pytest.approx(exp_rstar, abs=1e-6)
        assert float(toks[3]) == pytest.approx(exp_eps, abs=1e-8)
        assert float(toks[4]) == pytest.approx(exp_rstar, abs=1e-6)
        assert float(toks[5]) == pytest.approx(exp_eps / 2.0, abs=1e-9)
        assert float(toks[6]) == pytest.approx(exp_mass, abs=1e-4)


def test_off300rc1_type_names_opc3_disjoint_and_qprep_limits():
    prm_secs = _parse_prm_sections(OFF300_PRM.read_text(encoding="utf-8"))
    opc3_secs = _parse_prm_sections(OPC3_PRM.read_text(encoding="utf-8"))
    opc3_types = {line.split()[0] for line in opc3_secs["atom_types"]}
    divalent_types = {"MAG", "CAL", "ZIN"}

    all_types = [line.split()[0] for line in prm_secs["atom_types"]]
    assert len(all_types) == len(set(all_types))
    assert len(all_types) <= Q_MAX_SHRT
    assert divalent_types.issubset(set(all_types))

    rosemary_types = [t for t in all_types if t not in opc3_types and t not in divalent_types]
    assert len(rosemary_types) > 0
    for t in rosemary_types:
        assert TYPE_NAME_REGEX.match(t)
        assert t.startswith("R")
        assert t not in RESERVED_OPC3_TYPE_NAMES


def test_off300rc1_prm_parameter_uniqueness_and_negative_continuation():
    prm_secs = _parse_prm_sections(OFF300_PRM.read_text(encoding="utf-8"))

    # Bonds: unordered pair -> unique (k, r0)
    bonds: dict[tuple[str, str], tuple[str, str]] = {}
    for line in prm_secs["bonds"]:
        t0, t1, k, r0 = line.split()[:4]
        key = (t0, t1) if t0 <= t1 else (t1, t0)
        val = (k, r0)
        assert key not in bonds or bonds[key] == val
        bonds[key] = val

    # Angles: symmetric triple -> unique (k, theta0)
    angles: dict[tuple[str, str, str], tuple[str, str]] = {}
    for line in prm_secs["angles"]:
        t0, t1, t2, k, th = line.split()[:5]
        tup = (t0, t1, t2)
        key = tup if tup <= tup[::-1] else tup[::-1]
        val = (k, th)
        assert key not in angles or angles[key] == val
        angles[key] = val

    # Torsions: contiguous multi-term blocks, <= Q_MAX_TOR_TERMS per quartet, unique per symmetric quartet
    torsions_by_key: dict[tuple[str, str, str, str], list[tuple[float, float, float, float]]] = defaultdict(list)
    seen_keys: set[tuple[str, str, str, str]] = set()
    prev_key: tuple[str, str, str, str] | None = None
    in_cont = False
    for line in prm_secs["torsions"]:
        t0, t1, t2, t3, fk, mult, phase, idivf = line.split()[:8]
        tup = (t0, t1, t2, t3)
        key = tup if tup <= tup[::-1] else tup[::-1]
        if not in_cont:
            assert key not in seen_keys, f"Duplicate non-contiguous torsion block for {key}"
            seen_keys.add(key)
        else:
            assert key == prev_key
        m_val = float(mult)
        in_cont = m_val < 0.0
        prev_key = key
        torsions_by_key[key].append((float(fk), m_val, float(phase), float(idivf)))

    assert not in_cont
    for key, terms in torsions_by_key.items():
        assert 1 <= len(terms) <= Q_MAX_TOR_TERMS

    # Impropers: unordered multiset -> unique (k, phase); negative k is supported if present.
    impropers: dict[tuple[str, str, str, str], tuple[str, str]] = {}
    for line in prm_secs["impropers"]:
        t0, t1, t2, t3, fk, phase = line.split()[:6]
        assert np.isfinite(float(fk))
        ukey: tuple[str, str, str, str] = tuple(sorted((t0, t1, t2, t3)))  # type: ignore[assignment]
        val = (fk, phase)
        assert ukey not in impropers or impropers[ukey] == val
        impropers[ukey] = val

    # Also verify negative-k impropers (such as Rosemary i5) are handled cleanly by refine_atom_types.
    cls_neg, _ = refine_atom_types(
        ["N1", "N2", "C1", "C2"],
        {"N1": ("N", "i5"), "N2": ("N", "n2"), "C1": ("C", "c1"), "C2": ("C", "c1")},
        [],
        [],
        [],
        [(("N1", "N2", "C1", "C2"), (-2.341750 / 3.0, 180.0))],
    )
    assert len(cls_neg) == 4


def test_tripeptide_flanks_match_off300rc1_lib():
    rosemary_res = _parse_lib_residues(OFF300_LIB.read_text(encoding="utf-8"))
    cap_map = {
        "ACE": ("ACE", {"HH31": "H1", "HH32": "H2", "HH33": "H3"}),
        "NMA": ("NME", {"CA": "C", "HA1": "H1", "HA2": "H2", "HA3": "H3"}),
    }
    for name in ("A", "G", "X"):
        pdb_path = FLANKS_DIR / f"flanks_{name}.pdb"
        by_res: dict[tuple[int, str], set[str]] = {}
        for line in pdb_path.read_text(encoding="utf-8").splitlines():
            if not line.startswith("ATOM"):
                continue
            rnum = int(line[22:26])
            rname = line[17:20].strip()
            aname = line[12:16].strip()
            if rname == "XXX":
                continue
            if rname in cap_map:
                rname, am = cap_map[rname]
                aname = am.get(aname, aname)
            by_res.setdefault((rnum, rname), set()).add(aname)
        for (_, rname), atoms in by_res.items():
            assert rname in rosemary_res
            lib_atoms = {a[0] for a in rosemary_res[rname]["atoms"]}  # type: ignore[index]
            assert atoms == lib_atoms


def test_partition_refinement_algorithm_offline():
    # Toy system: A1/A2 share initial class but A1-B vs A2-B have different bond lengths,
    # and C1/C2 share initial class but unordered improper {X, Y, C1, Z} vs {X, Y, C2, Z} differs.
    templates = ["A1", "A2", "B", "C1", "C2", "X", "Y", "Z"]
    init = {
        "A1": ("C", "c1"),
        "A2": ("C", "c1"),
        "B": ("N", "n1"),
        "C1": ("O", "o1"),
        "C2": ("O", "o1"),
        "X": ("C", "c2"),
        "Y": ("N", "n2"),
        "Z": ("H", "h1"),
    }
    bonds = [(("A1", "B"), (300.0, 1.50)), (("B", "A2"), (300.0, 1.35))]
    angles = [(("A1", "B", "X"), (50.0, 109.5)), (("X", "B", "A2"), (50.0, 120.0))]
    propers = [(("A1", "B", "X", "Y"), ((1.0, 2, 180.0, 1.0),))]
    impropers = [
        (("X", "Y", "C1", "Z"), (3.0, 180.0)),
        (("Z", "C2", "X", "Y"), (1.5, 180.0)),
    ]
    cls, iters = refine_atom_types(templates, init, bonds, angles, propers, impropers)
    assert iters >= 1
    assert cls["A1"] != cls["A2"]
    assert cls["C1"] != cls["C2"]

    assert encode_rosemary_type_name(0) == "R000"
    assert encode_rosemary_type_name(35) == "R00Z"
    with pytest.raises(ValueError):
        encode_rosemary_type_name(0, width=2, reserved=frozenset({"R00"}))


def test_spread_residual_uniformly_offline():
    adj, residual = spread_residual_uniformly([0.5, -0.45, 0.05], 0)
    assert residual == pytest.approx(0.10, abs=1e-12)
    assert sum(adj) == pytest.approx(0.0, abs=1e-12)


def test_optimize_popc_and_enforce_charge_group_neutrality_offline():
    defs = load_amber14sb_residue_definitions(AMBER_LIB)
    pop_orig = defs["POP"]
    assert [len(g) for g in pop_orig.charge_groups] == [38, 46, 50]

    pop_opt = optimize_popc_charge_groups(pop_orig)
    assert [len(g) for g in pop_opt.charge_groups] == [44, 43, 47]
    for atom in ("C12", "H2R", "H2S", "C22", "H22R", "H22S"):
        assert atom in pop_opt.charge_groups[0]
        assert atom not in pop_opt.charge_groups[1]
        assert atom not in pop_opt.charge_groups[2]

    # Inject realistic per-group residuals matching Rosemary intact-POP NAGL magnitudes.
    raw = np.zeros(len(pop_opt.atom_names), dtype=float)
    name_to_idx = {name: i for i, name in enumerate(pop_opt.atom_names)}
    raw[name_to_idx["C11"]] = -0.099377
    raw[name_to_idx["C13"]] = +0.037871
    raw[name_to_idx["C23"]] = +0.061506
    adj, max_clamp, max_grp_res = enforce_charge_group_neutrality(
        raw, pop_opt.atom_names, pop_opt.charge_groups, pop_opt.net_charge
    )
    assert max_clamp <= 0.0025
    assert max_grp_res == pytest.approx(0.099377, abs=1e-6)
    adj_map = dict(zip(pop_opt.atom_names, adj))
    for grp in pop_opt.charge_groups:
        assert sum(adj_map[a] for a in grp) == pytest.approx(0.0, abs=1e-12)

    # Excessively large group residual must fail loudly instead of clamping silently.
    raw_bad = raw.copy()
    raw_bad[name_to_idx["C11"]] = -0.60
    raw_bad[name_to_idx["C13"]] = +0.60
    with pytest.raises(RuntimeError):
        enforce_charge_group_neutrality(
            raw_bad, pop_opt.atom_names, pop_opt.charge_groups, pop_opt.net_charge
        )


def test_all_modern_ff_libs_large_residues_have_neutral_charge_groups():
    # Legacy 52-atom united-atom POP templates predate explicit [charge_groups] and are not
    # part of the modern all-atom / candidate membrane force fields.
    legacy_united_atom_libs = frozenset({"OPLS2005.lib", "OPLS2015.lib", "popc_hugo.lib"})
    checked_libs: set[str] = set()

    for lib_path in sorted(FF_DIR.glob("*.lib")):
        if lib_path.name in legacy_united_atom_libs:
            continue
        checked_libs.add(lib_path.name)
        residues = _parse_lib_residues(lib_path.read_text(encoding="utf-8", errors="replace"))
        for resname, entry in residues.items():
            atoms = entry["atoms"]  # type: ignore[assignment]
            if len(atoms) <= 40:
                continue
            cgps = entry["charge_groups"]  # type: ignore[assignment]
            assert len(cgps) >= 2, f"{lib_path.name} {resname} (>40 atoms) has ncgp={len(cgps)} < 2"
            atom_names = [a[0] for a in atoms]
            q_by_atom = {a[0]: a[2] for a in atoms}
            flat_cg = [tok for grp in cgps for tok in grp]
            assert len(flat_cg) == len(atom_names), (
                f"{lib_path.name} {resname} [charge_groups] atom count {len(flat_cg)} != {len(atom_names)}"
            )
            assert set(flat_cg) == set(atom_names), (
                f"{lib_path.name} {resname} [charge_groups] do not cover 100% of atoms"
            )
            for idx, grp in enumerate(cgps):
                grp_sum = sum(q_by_atom[a] for a in grp)
                assert abs(grp_sum - round(grp_sum)) <= 1e-5, (
                    f"{lib_path.name} {resname} cg[{idx}] sum={grp_sum:+.6f} is not integer-neutral"
                )

    assert {"AMBER14sb.lib", "OFF230_ff14SB.lib", "OFF300rc1.lib", "OPLSAAM.lib"} <= checked_libs

    off300_pop = _parse_lib_residues(OFF300_LIB.read_text(encoding="utf-8"))["POP"]
    assert [len(g) for g in off300_pop["charge_groups"]] == [44, 43, 47]  # type: ignore[index]
    pop_header = next(
        line for line in OFF300_LIB.read_text(encoding="utf-8").splitlines() if line.startswith("{POP}")
    )
    assert "max_cg_clamp_e:" in pop_header


def test_render_off300rc1_lib_raises_on_missing_or_non_neutral_charge_groups():
    spec = importlib.util.spec_from_file_location("build_rosemary_library_testmod", BUILD_SCRIPT)
    assert spec is not None and spec.loader is not None
    builder_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(builder_mod)

    atom_names = tuple(f"C{i}" for i in range(1, 43))
    elements = tuple("C" for _ in atom_names)
    bonds = tuple((atom_names[i], atom_names[i + 1]) for i in range(len(atom_names) - 1))
    report = RefinementReport(
        coverage_molecules=1,
        atom_templates=42,
        initial_classes=1,
        final_classes=1,
        iterations=0,
        bond_types=1,
        angle_types=0,
        proper_quartets=0,
        proper_lines=0,
        improper_types=0,
        max_proper_terms=0,
    )
    typed_lib = RosemaryTypedLibrary(
        atom_types=(),
        residue_atom_types={"BIG": tuple("R000" for _ in atom_names)},
        residue_impropers={},
        bonds=(),
        angles=(),
        torsions=(),
        impropers=(),
        report=report,
    )

    def _make_template(cgs: tuple[tuple[str, ...], ...], charges: tuple[float, ...]) -> ChargedResidueTemplate:
        defn = ResidueDefinition(
            name="BIG",
            atom_names=atom_names,
            elements=elements,
            bonds=bonds,
            head_atom=None,
            tail_atom=None,
            charge_groups=cgs,
            net_charge=0,
        )
        return ChargedResidueTemplate(
            definition=defn,
            raw_charges=charges,
            charges=charges,
            residual=0.0,
            flagged=False,
            fragment_description="synthetic",
        )

    zeros = tuple(0.0 for _ in atom_names)

    # (1) >40-atom residue with empty charge_groups must raise RuntimeError
    with pytest.raises(RuntimeError):
        builder_mod.render_off300rc1_lib(
            {"BIG": _make_template((), zeros)},
            typed_lib,
            OPC3_LIB,
            "synthetic.offxml",
            "0" * 64,
        )

    # (2) >40-atom residue with non-integer charge_groups must raise RuntimeError (never silently drop)
    non_neutral = list(zeros)
    non_neutral[0] = +0.15
    non_neutral[21] = -0.15
    with pytest.raises(RuntimeError):
        builder_mod.render_off300rc1_lib(
            {"BIG": _make_template((atom_names[:21], atom_names[21:]), tuple(non_neutral))},
            typed_lib,
            OPC3_LIB,
            "synthetic.offxml",
            "0" * 64,
        )

    # (3) >40-atom residue with incomplete charge_groups coverage must raise RuntimeError
    with pytest.raises(RuntimeError):
        builder_mod.render_off300rc1_lib(
            {"BIG": _make_template((atom_names[:20], atom_names[21:]), zeros)},
            typed_lib,
            OPC3_LIB,
            "synthetic.offxml",
            "0" * 64,
        )

    # (4) Valid 2-group neutral coverage renders [charge_groups] cleanly
    rendered = builder_mod.render_off300rc1_lib(
        {"BIG": _make_template((atom_names[:21], atom_names[21:]), zeros)},
        typed_lib,
        OPC3_LIB,
        "synthetic.offxml",
        "0" * 64,
    )
    parsed = _parse_lib_residues(rendered)["BIG"]
    assert len(parsed["charge_groups"]) == 2  # type: ignore[arg-type]


@qprep_required
def test_qprep_builds_dipeptides_pop_and_flanks():
    defs = load_amber14sb_residue_definitions(AMBER_LIB)

    def _write_seq(seq: tuple[str, ...], path: Path) -> None:
        lines: list[str] = []
        serial = 1
        for ri, rname in enumerate(seq, start=1):
            for aname, elem in zip(defs[rname].atom_names, defs[rname].elements):
                x, y = (serial % 20) * 1.5, (serial // 20) * 1.5
                lines.append(
                    f"ATOM  {serial:5d} {aname:<4s} {rname:<4s} {ri:4d}    "
                    f"{x:8.3f}{y:8.3f}{0.0:8.3f}  1.00  0.00          {elem:>2s}"
                )
                serial += 1
        lines.append("END")
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        for name, seq in (
            ("ace_ala_nme", ("ACE", "ALA", "NME")),
            ("ace_pro_nme", ("ACE", "PRO", "NME")),
            ("ace_hyp_nme", ("ACE", "HYP", "NME")),
            ("ace_hip_nme", ("ACE", "HIP", "NME")),
            ("ace_tpo_nme", ("ACE", "TPO", "NME")),
            ("npro_nme", ("NPRO", "NME")),
            ("nala_cala", ("NALA", "CALA")),
            ("ace_chyp", ("ACE", "CHYP")),
            ("ace_ala_nhe", ("ACE", "ALA", "NHE")),
            ("pop", ("POP",)),
        ):
            pdb = td_p / f"{name}.pdb"
            _write_seq(seq, pdb)
            _run_qprep_topology(pdb)

        # CYX disulfide dimer
        cyx_pdb = td_p / "cyx_dimer.pdb"
        cyx_seq = ("ACE", "CYX", "NME", "ACE", "CYX", "NME")
        _write_seq(cyx_seq, cyx_pdb)
        sg1 = 1 + len(defs["ACE"].atom_names) + defs["CYX"].atom_names.index("SG")
        sg2 = 1 + sum(len(defs[r].atom_names) for r in cyx_seq[:4]) + defs["CYX"].atom_names.index("SG")
        _run_qprep_topology(cyx_pdb, extra_cmds=f"addbond {sg1} {sg2} y\n")

        # Tripeptide flanks A, G, X
        cap_map = {
            "ACE": ("ACE", {"HH31": "H1", "HH32": "H2", "HH33": "H3"}),
            "NMA": ("NME", {"CA": "C", "HA1": "H1", "HA2": "H2", "HA3": "H3"}),
        }
        for name in ("A", "G", "X"):
            mapped: list[str] = []
            for line in (FLANKS_DIR / f"flanks_{name}.pdb").read_text(encoding="utf-8").splitlines():
                if not line.startswith("ATOM"):
                    continue
                rn = line[17:20].strip()
                an = line[12:16].strip()
                if rn == "XXX":
                    rn = "GLY"
                elif rn in cap_map:
                    rn, am = cap_map[rn]
                    an = am.get(an, an)
                mapped.append(f"{line[:12]}{an:<4s} {rn:<3s}{line[20:]}")
            fp = td_p / f"flanks_{name}.pdb"
            fp.write_text("\n".join(mapped) + "\nEND\n", encoding="utf-8")
            _run_qprep_topology(fp)


@pytest.mark.openff
@pytest.mark.skipif(not HAS_OPENFF, reason="openff.toolkit / openff.interchange not installed")
def test_rosemary_build_reproducible_byte_identical():
    with tempfile.TemporaryDirectory() as d1, tempfile.TemporaryDirectory() as d2:
        for out_dir in (d1, d2):
            subprocess.run(
                [sys.executable, str(BUILD_SCRIPT), "--out-dir", out_dir],
                check=True,
                capture_output=True,
                text=True,
            )
        lib1 = Path(d1, "OFF300rc1.lib").read_bytes()
        lib2 = Path(d2, "OFF300rc1.lib").read_bytes()
        prm1 = Path(d1, "OFF300rc1.prm").read_bytes()
        prm2 = Path(d2, "OFF300rc1.prm").read_bytes()
        assert lib1 == lib2
        assert prm1 == prm2

        # Also compare against committed OFF300rc1.{lib,prm} ignoring only git-dirty indicator in * Generated :
        def _strip_gen(raw: bytes) -> list[str]:
            return [
                l for l in raw.decode("utf-8").splitlines()
                if not l.startswith("* Generated :")
            ]

        assert _strip_gen(lib1) == _strip_gen(OFF300_LIB.read_bytes())
        assert _strip_gen(prm1) == _strip_gen(OFF300_PRM.read_bytes())


if __name__ == "__main__":
    test_off300rc1_files_exist_provenance_options_and_markers()
    test_off300rc1_covers_all_protein_popc_and_opc3_residues_with_exact_integer_charges()
    test_off300rc1_includes_opc3_divalent_ions()
    test_off300rc1_type_names_opc3_disjoint_and_qprep_limits()
    test_off300rc1_prm_parameter_uniqueness_and_negative_continuation()
    test_tripeptide_flanks_match_off300rc1_lib()
    test_partition_refinement_algorithm_offline()
    test_spread_residual_uniformly_offline()
    test_optimize_popc_and_enforce_charge_group_neutrality_offline()
    test_all_modern_ff_libs_large_residues_have_neutral_charge_groups()
    test_render_off300rc1_lib_raises_on_missing_or_non_neutral_charge_groups()
    if QPREP.is_file():
        test_qprep_builds_dipeptides_pop_and_flanks()
    if HAS_OPENFF:
        test_rosemary_build_reproducible_byte_identical()
    print("OK: test_rosemary_builder passed")
