"""Tests for OpenFF Rosemary (``OFF300rc1``) residue-template + POPC generator (FF-09)."""

from __future__ import annotations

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

from QligFEP.forcefields.protein_templates import (
    load_amber14sb_residue_definitions,
    spread_residual_uniformly,
)
from QligFEP.forcefields.typing import (
    Q_MAX_SHRT,
    Q_MAX_TOR_TERMS,
    RESERVED_OPC3_TYPE_NAMES,
    TYPE_NAME_REGEX,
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
            residues[cur] = {"atoms": [], "bonds": [], "impropers": [], "connections": [], "info": {}}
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

    # All protein + POPC residues from AMBER14sb.lib plus HOH, CWT, and 9 OPC3 ions
    assert set(amber_defs.keys()).issubset(rosemary_res.keys())
    assert set(opc3_res.keys()).issubset(rosemary_res.keys())
    assert set(rosemary_res.keys()) == set(amber_defs.keys()) | set(opc3_res.keys())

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


def test_off300rc1_type_names_opc3_disjoint_and_qprep_limits():
    prm_secs = _parse_prm_sections(OFF300_PRM.read_text(encoding="utf-8"))
    opc3_secs = _parse_prm_sections(OPC3_PRM.read_text(encoding="utf-8"))
    opc3_types = {line.split()[0] for line in opc3_secs["atom_types"]}

    all_types = [line.split()[0] for line in prm_secs["atom_types"]]
    assert len(all_types) == len(set(all_types))
    assert len(all_types) <= Q_MAX_SHRT

    rosemary_types = [t for t in all_types if t not in opc3_types]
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
    test_off300rc1_type_names_opc3_disjoint_and_qprep_limits()
    test_off300rc1_prm_parameter_uniqueness_and_negative_continuation()
    test_tripeptide_flanks_match_off300rc1_lib()
    test_partition_refinement_algorithm_offline()
    test_spread_residual_uniformly_offline()
    if QPREP.is_file():
        test_qprep_builds_dipeptides_pop_and_flanks()
    if HAS_OPENFF:
        test_rosemary_build_reproducible_byte_identical()
    print("OK: test_rosemary_builder passed")
