#!/usr/bin/env python3
"""Generate ``src/QligFEP/FF/OFF230_ff14SB.{lib,prm}`` from ``AMBER14sb.{lib,prm}``.

Produces the Sage 2.3.0 + ff14SB companion force field for Q:

- ``OFF230_ff14SB.lib``: copies all protein residues (standard, protonation
  states, N/C termini, caps), ``TPO``/``SEP``, Lipid21 ``POP``, DNA ``DA..DTN``,
  TIP3P ``HOH`` and ``CWT``, and ions from ``AMBER14sb.lib`` with a QligFEP
  provenance header, while fixing pre-existing ``AMBER14sb.lib`` improper
  atom-ordering mismatches (Bug B) on ``HID/HIE/HIP/HYP/PHE/PRO/TRP/TYR`` (and
  their ``N*``/``C*`` variants) plus ``CHYP``'s C-terminal improper to match
  OpenMM ``amber14/protein.ff14SB.xml`` and AmberTools ``ff14SB``.
- ``OFF230_ff14SB.prm``: updates ``[options]`` to ``name Q-OpenFF230-ff14SB``,
  ``scale_14 0.833333``, and ``coulomb_constant 332.0637`` (Decision D3),
  prepends the provenance header, removes the spurious ``C N CT O 1.1``
  unordered improper override (Bug A, which hijacked ``ACE`` carbonyls from
  ``? C O ? 10.5``), and preserves all protein, water, ion, POPC, phosaa14SB,
  DNA BSC1, and ``! Ligand ... parameters`` marker blocks.

Usage::

    PYTHONPATH=src python scripts/build_off230_ff14sb.py
    PYTHONPATH=src python scripts/build_off230_ff14sb.py --check
"""

from __future__ import annotations

import argparse
import hashlib
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from QligFEP.provenance import provenance_header  # noqa: E402

FF_DIR = SRC_DIR / "QligFEP" / "FF"
DEFAULT_SRC_LIB = FF_DIR / "AMBER14sb.lib"
DEFAULT_SRC_PRM = FF_DIR / "AMBER14sb.prm"
DEFAULT_OUT_LIB = FF_DIR / "OFF230_ff14SB.lib"
DEFAULT_OUT_PRM = FF_DIR / "OFF230_ff14SB.prm"

COMPANION_OFFXML = "openff_unconstrained-2.3.0.offxml"
COMPANION_OFFXML_SHA256 = "65b926cf38ae4bc2f6f9cac907c3cadba154cc84988dd10ab2c3895aaf2dd995"
COMPANION_NAGL_MODEL = "openff-gnn-am1bcc-1.0.0.pt"

SCALE_14_OPENFF = "0.833333"
COULOMB_CONSTANT_OPENMM = "332.0637"
PRM_NAME = "Q-OpenFF230-ff14SB"

REQUIRED_LIGAND_MARKERS: tuple[str, ...] = (
    "! Ligand vdW parameters",
    "! Ligand bond parameters",
    "! Ligand angle parameters",
    "! Ligand torsion parameters",
    "! Ligand improper parameters",
)

# Bug B: AMBER14sb.lib improper atom-order corrections to match OpenMM
# amber14/protein.ff14SB.xml / AmberTools ff14SB dihedral axis {central, b}
# while keeping the central atom at position 2 (required by qprep's impcode
# 1-wildcard `? A* B C` matcher, which checks tj == A*).
_HID_IMPROPER_FIXES: dict[tuple[str, str, str, str], tuple[str, str, str, str]] = {
    ("CE1", "ND1", "CG", "HD1"): ("CG", "ND1", "CE1", "HD1"),
    ("CG", "CD2", "HD2", "NE2"): ("CG", "CD2", "NE2", "HD2"),
    ("HE1", "CE1", "ND1", "NE2"): ("ND1", "CE1", "NE2", "HE1"),
}
_HIE_IMPROPER_FIXES: dict[tuple[str, str, str, str], tuple[str, str, str, str]] = {
    ("CD2", "NE2", "CE1", "HE2"): ("CE1", "NE2", "CD2", "HE2"),
    ("CG", "CD2", "HD2", "NE2"): ("CG", "CD2", "NE2", "HD2"),
    ("HE1", "CE1", "ND1", "NE2"): ("ND1", "CE1", "NE2", "HE1"),
}
_HIP_IMPROPER_FIXES: dict[tuple[str, str, str, str], tuple[str, str, str, str]] = {
    ("CE1", "ND1", "CG", "HD1"): ("CG", "ND1", "CE1", "HD1"),
    ("CD2", "NE2", "CE1", "HE2"): ("CE1", "NE2", "CD2", "HE2"),
    ("CG", "CD2", "HD2", "NE2"): ("CG", "CD2", "NE2", "HD2"),
    ("HE1", "CE1", "ND1", "NE2"): ("ND1", "CE1", "NE2", "HE1"),
}
_PHE_TYR_IMPROPER_FIXES: dict[tuple[str, str, str, str], tuple[str, str, str, str]] = {
    ("CE2", "CD2", "CG", "HD2"): ("CG", "CD2", "CE2", "HD2"),
    ("CD2", "CE2", "CZ", "HE2"): ("CZ", "CE2", "CD2", "HE2"),
    ("CE1", "CD1", "CG", "HD1"): ("CG", "CD1", "CE1", "HD1"),
    ("CB", "CG", "CD1", "CD2"): ("CD1", "CG", "CD2", "CB"),
}
_TRP_IMPROPER_FIXES: dict[tuple[str, str, str, str], tuple[str, str, str, str]] = {
    ("CE3", "CZ3", "CH2", "HZ3"): ("CH2", "CZ3", "CE3", "HZ3"),
    ("CD2", "CE3", "CZ3", "HE3"): ("CZ3", "CE3", "CD2", "HE3"),
    ("CG", "CD1", "HD1", "NE1"): ("CG", "CD1", "NE1", "HD1"),
    ("CB", "CG", "CD1", "CD2"): ("CD2", "CG", "CB", "CD1"),
}
_PRO_IMPROPER_FIXES: dict[tuple[str, str, str, str], tuple[str, str, str, str]] = {
    ("-C", "N", "CA", "CD"): ("-C", "N", "CD", "CA"),
}

IMPROPER_ORDER_FIXES: dict[str, dict[tuple[str, str, str, str], tuple[str, str, str, str]]] = {
    "HID": _HID_IMPROPER_FIXES,
    "NHID": _HID_IMPROPER_FIXES,
    "CHID": _HID_IMPROPER_FIXES,
    "HIE": _HIE_IMPROPER_FIXES,
    "NHIE": _HIE_IMPROPER_FIXES,
    "CHIE": _HIE_IMPROPER_FIXES,
    "HIP": _HIP_IMPROPER_FIXES,
    "NHIP": _HIP_IMPROPER_FIXES,
    "CHIP": _HIP_IMPROPER_FIXES,
    "PHE": _PHE_TYR_IMPROPER_FIXES,
    "NPHE": _PHE_TYR_IMPROPER_FIXES,
    "CPHE": _PHE_TYR_IMPROPER_FIXES,
    "TYR": _PHE_TYR_IMPROPER_FIXES,
    "NTYR": _PHE_TYR_IMPROPER_FIXES,
    "CTYR": _PHE_TYR_IMPROPER_FIXES,
    "TRP": _TRP_IMPROPER_FIXES,
    "NTRP": _TRP_IMPROPER_FIXES,
    "CTRP": _TRP_IMPROPER_FIXES,
    "PRO": _PRO_IMPROPER_FIXES,
    "CPRO": _PRO_IMPROPER_FIXES,
    "HYP": _PRO_IMPROPER_FIXES,
    "CHYP": {
        **_PRO_IMPROPER_FIXES,
        ("CA", "C", "+N", "O"): ("CA", "C", "O", "OXT"),
    },
}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _verify_companion_offxml_sha256() -> None:
    """If openforcefields is installed locally, verify companion OFFXML SHA-256."""
    try:
        import openforcefields
    except ImportError:
        return
    for root in openforcefields.get_forcefield_dirs_paths():
        cand = Path(root) / COMPANION_OFFXML
        if cand.is_file():
            actual = _sha256_file(cand)
            if actual != COMPANION_OFFXML_SHA256:
                raise RuntimeError(
                    f"SHA-256 mismatch for {cand}: got {actual}, expected {COMPANION_OFFXML_SHA256}"
                )
            return


def _provenance_details(src_name: str, src_sha256: str) -> dict[str, object]:
    return {
        "ForceField": PRM_NAME,
        "CopiedFrom": f"{src_name} (sha256:{src_sha256[:16]})",
        "CompanionOFFXML": COMPANION_OFFXML,
        "OFFXML_SHA256": COMPANION_OFFXML_SHA256,
        "NAGL_Model": COMPANION_NAGL_MODEL,
    }


def render_off230_ff14sb_lib(src_lib_path: Path) -> str:
    """Render ``OFF230_ff14SB.lib`` from ``AMBER14sb.lib`` with Bug B fixes and provenance."""
    src_text = src_lib_path.read_text(encoding="utf-8")
    src_sha = _sha256_file(src_lib_path)
    header = provenance_header(
        "scripts/build_off230_ff14sb.py",
        details=_provenance_details(src_lib_path.name, src_sha),
    )

    out_lines: list[str] = []
    cur_res: str | None = None
    cur_sec: str | None = None
    applied: set[tuple[str, tuple[str, str, str, str]]] = set()

    for line in src_text.splitlines(keepends=True):
        stripped = line.strip()
        if stripped and not stripped.startswith("*"):
            res_m = re.match(r"^\{([^}]+)\}", stripped)
            if res_m:
                cur_res = res_m.group(1)
                cur_sec = None
                out_lines.append(line)
                continue
            sec_m = re.match(r"^\[([^]]+)\]", stripped)
            if sec_m:
                cur_sec = sec_m.group(1).lower()
                out_lines.append(line)
                continue
            if cur_res in IMPROPER_ORDER_FIXES and cur_sec == "impropers":
                content = stripped.split("!", 1)[0].strip()
                parts = content.split()
                if len(parts) >= 4:
                    key = (parts[0], parts[1], parts[2], parts[3])
                    repl = IMPROPER_ORDER_FIXES[cur_res].get(key)
                    if repl is not None:
                        applied.add((cur_res, key))
                        out_lines.append(
                            f"        {repl[0]:<6s}{repl[1]:<6s}{repl[2]:<6s}{repl[3]}\n"
                        )
                        continue
        out_lines.append(line)

    expected = {(r, k) for r, fixes in IMPROPER_ORDER_FIXES.items() for k in fixes}
    missing = expected - applied
    if missing:
        raise RuntimeError(f"Failed to apply expected .lib improper fixes: {sorted(missing)}")

    return header + "".join(out_lines)


def render_off230_ff14sb_prm(src_prm_path: Path) -> str:
    """Render ``OFF230_ff14SB.prm`` from ``AMBER14sb.prm`` with D3 options, Bug A fix, and provenance."""
    src_text = src_prm_path.read_text(encoding="utf-8")
    for marker in REQUIRED_LIGAND_MARKERS:
        if marker not in src_text:
            raise ValueError(f"Missing required marker {marker!r} in {src_prm_path}")

    src_sha = _sha256_file(src_prm_path)
    header = provenance_header(
        "scripts/build_off230_ff14sb.py",
        details=_provenance_details(src_prm_path.name, src_sha),
    )

    out_lines: list[str] = []
    cur_section = ""
    saw_name = False
    saw_scale14 = False
    saw_coulomb = False
    removed_bug_a = False

    for line in src_text.splitlines(keepends=True):
        stripped = line.strip()
        sec_match = re.match(r"^\[([^]]+)\]", stripped)
        if sec_match:
            if cur_section == "options" and not saw_coulomb:
                out_lines.append(
                    f"coulomb_constant               {COULOMB_CONSTANT_OPENMM} ! kcal*A/(mol*e^2) (OpenMM/D3)\n"
                )
                saw_coulomb = True
            cur_section = sec_match.group(1).lower()
            out_lines.append(line)
            continue

        if cur_section == "options" and stripped and not stripped.startswith(("!", "*", "#")):
            key = stripped.split("!", 1)[0].split()[0].lower()
            if key == "name":
                out_lines.append(f"name                           {PRM_NAME}\n")
                saw_name = True
                continue
            if key == "scale_14":
                out_lines.append(
                    f"scale_14                       {SCALE_14_OPENFF} ! electrostatic 1-4 scaling factor (OpenFF/D3)\n"
                )
                saw_scale14 = True
                if not saw_coulomb:
                    out_lines.append(
                        f"coulomb_constant               {COULOMB_CONSTANT_OPENMM} ! kcal*A/(mol*e^2) (OpenMM/D3)\n"
                    )
                    saw_coulomb = True
                continue
            if key == "coulomb_constant":
                out_lines.append(
                    f"coulomb_constant               {COULOMB_CONSTANT_OPENMM} ! kcal*A/(mol*e^2) (OpenMM/D3)\n"
                )
                saw_coulomb = True
                continue

        # Bug A: C N CT O 1.1 (central N in Amber parm10, never occurs in proteins) overrides
        # ? C O ? 10.5 in Q's unordered impcode lookup and hijacks ACE (CH3, C, +N, O).
        if cur_section == "impropers" and stripped and not stripped.startswith(("!", "*", "#")):
            parts = stripped.split("!", 1)[0].split()
            if len(parts) >= 6 and parts[:4] == ["C", "N", "CT", "O"]:
                removed_bug_a = True
                out_lines.append(
                    "* Removed C N CT O 1.1 180.0 (FF-04 Bug A: unordered impcode override hijacked ACE carbonyls from ? C O ? 10.5)\n"
                )
                continue

        out_lines.append(line)

    if not (saw_name and saw_scale14 and saw_coulomb):
        raise RuntimeError(
            f"Failed to update all [options] keys in {src_prm_path}: "
            f"name={saw_name}, scale_14={saw_scale14}, coulomb_constant={saw_coulomb}"
        )
    if not removed_bug_a:
        raise RuntimeError(f"Expected 'C N CT O' improper line not found in {src_prm_path}")

    return header + "".join(out_lines)


def build(
    src_lib: Path = DEFAULT_SRC_LIB,
    src_prm: Path = DEFAULT_SRC_PRM,
    out_lib: Path = DEFAULT_OUT_LIB,
    out_prm: Path = DEFAULT_OUT_PRM,
    *,
    check_only: bool = False,
) -> tuple[str, str]:
    """Generate (or verify with ``check_only=True``) ``OFF230_ff14SB.{lib,prm}``."""
    _verify_companion_offxml_sha256()
    lib_text = render_off230_ff14sb_lib(src_lib)
    prm_text = render_off230_ff14sb_prm(src_prm)

    if check_only:
        for path, expected in ((out_lib, lib_text), (out_prm, prm_text)):
            if not path.is_file():
                raise FileNotFoundError(f"Missing generated file: {path}")
            actual = path.read_text(encoding="utf-8")
            norm = lambda s: re.sub(r"^\* (?:Date|Generated)\s*:.*\n", "", s, flags=re.M)
            if norm(actual) != norm(expected):
                raise AssertionError(f"{path} differs from build_off230_ff14sb.py output")
        return lib_text, prm_text

    out_lib.parent.mkdir(parents=True, exist_ok=True)
    out_lib.write_text(lib_text, encoding="utf-8")
    out_prm.write_text(prm_text, encoding="utf-8")
    return lib_text, prm_text


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src-lib", type=Path, default=DEFAULT_SRC_LIB)
    parser.add_argument("--src-prm", type=Path, default=DEFAULT_SRC_PRM)
    parser.add_argument("--out-lib", type=Path, default=DEFAULT_OUT_LIB)
    parser.add_argument("--out-prm", type=Path, default=DEFAULT_OUT_PRM)
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify existing OFF230_ff14SB.{lib,prm} match the generator without overwriting.",
    )
    args = parser.parse_args()
    build(
        src_lib=args.src_lib,
        src_prm=args.src_prm,
        out_lib=args.out_lib,
        out_prm=args.out_prm,
        check_only=args.check,
    )
    mode = "OK:" if args.check else "Generated:"
    print(f"{mode} {args.out_lib} and {args.out_prm}")


if __name__ == "__main__":
    main()
