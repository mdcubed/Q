#!/usr/bin/env python3
"""Build the OpenFF Rosemary (``OFF300rc1``) Q residue-template library and parameter file.

Generates ``src/QligFEP/FF/OFF300rc1.lib`` and ``src/QligFEP/FF/OFF300rc1.prm`` from
``openff_unconstrained-3.0.0-rc1.offxml`` by combining:

1. Capped-fragment / intact-POPC NAGL charges from ``QligFEP.forcefields.protein_templates``;
2. Deterministic partition-refinement atom typing from ``QligFEP.forcefields.typing``;
3. Bundled OPC3 water (``HOH``, ``CWT``) and 9 monovalent ions from
   ``src/QligFEP/FF/fragments/opc3.{lib,prm}``.

Run with the OpenFF environment (e.g. ``openff_q``)::

    PYTHONPATH=src python scripts/build_rosemary_library.py
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import importlib
import os
import re
import sys
from pathlib import Path
from typing import Sequence

import numpy as np

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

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

from QligFEP.forcefields.protein_templates import (  # noqa: E402
    DEFAULT_NAGL_MODEL,
    DEFAULT_ROSEMARY_OFFXML,
    ChargedResidueTemplate,
    generate_protein_and_popc_templates,
    load_amber14sb_residue_definitions,
)
from QligFEP.forcefields.smirnoff_q import (  # noqa: E402
    _fmt_charge,
    _fmt_eps,
    round_charges_preserving_sum,
)
from QligFEP.forcefields.typing import (  # noqa: E402
    RosemaryTypedLibrary,
    generate_rosemary_typed_library,
)
from QligFEP.provenance import provenance_header  # noqa: E402

DEFAULT_OUT_DIR = SRC_DIR / "QligFEP" / "FF"
DEFAULT_FRAGMENTS_DIR = DEFAULT_OUT_DIR / "fragments"
DEFAULT_FLANKS_DIR = SRC_DIR / "QligFEP" / "INPUTS" / "tripeptide_templates"

COULOMB_CONSTANT_OPENMM = 332.0637
SCALE_14_OPENFF = 0.833333
VDW_SCALE_14 = 0.5
DEFAULT_IONS_OFFXML = "opc3-1.0.1.offxml"

# Structural divalent ions extracted programmatically from OpenFF OPC3 ion OFFXML (FF-05).
ROSEMARY_DIVALENT_IONS: tuple[tuple[str, str, str], ...] = (
    ("Mg2+", "[Mg+2]", "MAG"),
    ("Ca2+", "[Ca+2]", "CAL"),
    ("Zn2+", "[Zn+2]", "ZIN"),
)


class ExtractedDivalentIon:
    """Monatomic divalent ion parameters extracted from an OpenFF OPC3 OFFXML via Interchange."""

    __slots__ = ("symbol", "smiles", "q_name", "charge", "mass", "rmin_half", "eps", "vdw_id", "source_offxml")

    def __init__(
        self,
        *,
        symbol: str,
        smiles: str,
        q_name: str,
        charge: float,
        mass: float,
        rmin_half: float,
        eps: float,
        vdw_id: str,
        source_offxml: str,
    ) -> None:
        self.symbol = symbol
        self.smiles = smiles
        self.q_name = q_name
        self.charge = charge
        self.mass = mass
        self.rmin_half = rmin_half
        self.eps = eps
        self.vdw_id = vdw_id
        self.source_offxml = source_offxml


def extract_opc3_divalent_ions(
    ion_offxml: str | Path = DEFAULT_IONS_OFFXML,
) -> tuple[ExtractedDivalentIon, ...]:
    """Extract structural divalent ions (``MAG``, ``CAL``, ``ZIN``) from ``opc3-1.0.1.offxml``."""
    import openmm
    from openff.interchange import Interchange
    from openff.toolkit import ForceField, Molecule, Topology
    from openff.units import unit

    ion_offxml_path = resolve_offxml_path(str(ion_offxml))
    ff = ForceField(str(ion_offxml_path))
    sigma_to_rmin_half = (2.0 ** (1.0 / 6.0)) / 2.0
    extracted: list[ExtractedDivalentIon] = []
    for symbol, smiles, q_name in ROSEMARY_DIVALENT_IONS:
        mol = Molecule.from_smiles(smiles)
        ic = Interchange.from_smirnoff(ff, Topology.from_molecules([mol]))
        elec = ic["Electrostatics"]
        _, q_val = next(iter(elec.charges.items()))
        charge = float(q_val.m_as(unit.elementary_charge))

        vdw = ic["vdW"]
        vdw_key, vdw_pot_key = next(iter(vdw.key_map.items()))
        vdw_pot = vdw.potentials[vdw_pot_key]
        sigma = float(vdw_pot.parameters["sigma"].m_as(unit.angstrom))
        rmin_half = sigma * sigma_to_rmin_half
        eps = float(vdw_pot.parameters["epsilon"].m_as(unit.kilocalorie_per_mole))

        omm_sys = ic.to_openmm(combine_nonbonded_forces=False)
        mass = float(omm_sys.getParticleMass(0).value_in_unit(openmm.unit.dalton))

        extracted.append(
            ExtractedDivalentIon(
                symbol=symbol,
                smiles=smiles,
                q_name=q_name,
                charge=charge,
                mass=mass,
                rmin_half=rmin_half,
                eps=eps,
                vdw_id=str(vdw_pot_key.id or vdw_key),
                source_offxml=ion_offxml_path.name,
            )
        )
    return tuple(extracted)

# Standard AMBER cap-template remapping used by qresfep (matches registry.py qresfep_caps).
QRESFEP_CAP_MAP: dict[str, tuple[str, dict[str, str]]] = {
    "ACE": ("ACE", {"HH31": "H1", "HH32": "H2", "HH33": "H3"}),
    "NMA": ("NME", {"CA": "C", "HA1": "H1", "HA2": "H2", "HA3": "H3"}),
}


def resolve_offxml_path(offxml_name: str) -> Path:
    """Locate ``offxml_name`` on disk or inside ``openforcefields``."""
    direct = Path(offxml_name)
    if direct.is_file():
        return direct.resolve()
    import openforcefields

    base = Path(openforcefields.__file__).resolve().parent
    matches = list(base.rglob(offxml_name))
    if matches:
        return matches[0].resolve()
    raise FileNotFoundError(f"Could not locate OFFXML file {offxml_name!r}")


def _offxml_release_epoch(offxml_path: Path) -> str:
    """Parse ``<Date>YYYY-MM-DD</Date>`` from OFFXML into a deterministic UTC epoch string."""
    text = offxml_path.read_text(encoding="utf-8")
    match = re.search(r"<Date>\s*(\d{4}-\d{2}-\d{2})\s*</Date>", text)
    if match:
        moment = dt.datetime.strptime(match.group(1), "%Y-%m-%d").replace(tzinfo=dt.timezone.utc)
        return str(int(moment.timestamp()))
    return "1793577600"  # 2026-11-02T00:00:00Z fallback


def _parse_opc3_lib_residues(opc3_lib_path: Path) -> tuple[str, set[str]]:
    """Extract the residue blocks from ``opc3.lib`` without its leading provenance header."""
    text = opc3_lib_path.read_text(encoding="utf-8")
    idx = text.find("{HOH}")
    if idx < 0:
        raise RuntimeError(f"Could not find {{HOH}} block in {opc3_lib_path}")
    # Include the separator immediately preceding {HOH} if present.
    sep_idx = text.rfind("*---", 0, idx)
    body = text[sep_idx if sep_idx >= 0 else idx :].strip("\n") + "\n"
    resnames = set(re.findall(r"(?m)^\{([^}]+)\}", body))
    return body, resnames


def _parse_opc3_prm_sections(opc3_prm_path: Path) -> dict[str, list[str]]:
    """Parse ``[atom_types]``, ``[bonds]``, and ``[angles]`` lines from ``opc3.prm``."""
    sections: dict[str, list[str]] = {"atom_types": [], "bonds": [], "angles": []}
    current: str | None = None
    for raw in opc3_prm_path.read_text(encoding="utf-8").splitlines():
        stripped = raw.strip()
        if not stripped or stripped.startswith("*"):
            continue
        if stripped.startswith("[") and stripped.endswith("]"):
            sec = stripped[1:-1].strip().lower()
            current = sec if sec in sections else None
            continue
        if current is not None:
            sections[current].append(raw)
    return sections


def _module_version(module_name: str) -> str:
    """Return ``module.__version__`` or ``'unknown'`` when running offline without OpenFF."""
    try:
        mod = importlib.import_module(module_name)
    except ImportError:
        return "unknown"
    return str(getattr(mod, "__version__", "unknown"))


def _provenance_details(
    offxml_name: str,
    offxml_sha256: str,
    typed_lib: RosemaryTypedLibrary,
) -> dict[str, object]:
    rep = typed_lib.report
    return {
        "ForceField": offxml_name,
        "OFFXML_SHA256": offxml_sha256,
        "Toolkit": _module_version("openff.toolkit"),
        "Interchange": _module_version("openff.interchange"),
        "NAGL": _module_version("openff.nagl"),
        "NAGL_Model": DEFAULT_NAGL_MODEL,
        "TypedSummary": (
            f"{rep.final_classes} atom_types, {rep.bond_types} bonds, "
            f"{rep.angle_types} angles, {rep.proper_lines} torsion_lines, "
            f"{rep.improper_types} impropers"
        ),
    }


def _round_charge_groups_preserving_sum(
    resname: str,
    atom_names: Sequence[str],
    charges: Sequence[float],
    charge_groups: Sequence[Sequence[str]],
    *,
    decimals: int = 6,
) -> np.ndarray:
    """Validate 100% atom coverage and per-group integer neutrality, rounding each group cleanly."""
    expected_atoms = set(atom_names)
    seen_atoms: set[str] = set()
    for idx, grp in enumerate(charge_groups):
        if not grp:
            raise RuntimeError(f"Residue {resname!r} charge group {idx} is empty")
        for aname in grp:
            if aname not in expected_atoms:
                raise RuntimeError(
                    f"Residue {resname!r} charge group {idx} references unknown atom {aname!r}"
                )
            if aname in seen_atoms:
                raise RuntimeError(
                    f"Residue {resname!r} duplicates atom {aname!r} across [charge_groups]"
                )
            seen_atoms.add(aname)
    if seen_atoms != expected_atoms:
        missing = sorted(expected_atoms - seen_atoms)
        raise RuntimeError(
            f"Residue {resname!r} [charge_groups] omit {len(missing)} atom(s): {missing[:10]}"
        )

    q_by_atom = dict(zip(atom_names, (float(q) for q in charges)))
    rounded_by_atom: dict[str, float] = {}
    for idx, grp in enumerate(charge_groups):
        grp_vals = np.array([q_by_atom[a] for a in grp], dtype=float)
        grp_sum = float(grp_vals.sum())
        grp_target = round(grp_sum)
        if abs(grp_sum - grp_target) > 1e-5:
            raise RuntimeError(
                f"Residue {resname!r} charge group {idx} sum {grp_sum:+.6f} e differs from "
                f"integer {grp_target} by {abs(grp_sum - grp_target):.6e} > 1e-5 e"
            )
        grp_rounded = round_charges_preserving_sum(grp_vals, decimals=decimals)
        if abs(float(grp_rounded.sum()) - grp_target) > 1e-5:
            raise RuntimeError(
                f"Residue {resname!r} rounded charge group {idx} sum "
                f"{float(grp_rounded.sum()):+.6f} e differs from integer {grp_target}"
            )
        for aname, q_val in zip(grp, grp_rounded):
            rounded_by_atom[aname] = float(q_val)
    return np.array([rounded_by_atom[a] for a in atom_names], dtype=float)


def render_off300rc1_lib(
    templates: dict[str, ChargedResidueTemplate],
    typed_lib: RosemaryTypedLibrary,
    opc3_lib_path: Path,
    offxml_name: str,
    offxml_sha256: str,
    divalent_ions: Sequence[ExtractedDivalentIon] = (),
) -> str:
    """Render complete ``OFF300rc1.lib`` with protein residues, POPC, and OPC3 water/ions."""
    opc3_body, opc3_resnames = _parse_opc3_lib_residues(opc3_lib_path)
    overlap = set(templates.keys()) & opc3_resnames
    if overlap:
        raise RuntimeError(f"Residue name collision between templates and OPC3 fragments: {overlap}")
    div_resnames = {ion.q_name for ion in divalent_ions}
    if div_resnames & (set(templates.keys()) | opc3_resnames):
        raise RuntimeError(
            f"Divalent ion residue collision: {div_resnames & (set(templates.keys()) | opc3_resnames)}"
        )

    header = provenance_header(
        "scripts/build_rosemary_library.py",
        details=_provenance_details(offxml_name, offxml_sha256, typed_lib),
    )
    sep = "*--------------------------------------------------------------------------------\n"
    blocks: list[str] = [header, sep]

    for resname, tmpl in templates.items():
        defn = tmpl.definition
        types = typed_lib.residue_atom_types[resname]
        if len(defn.atom_names) > 40 and not defn.charge_groups:
            raise RuntimeError(
                f"Residue {resname!r} has {len(defn.atom_names)} atoms (>40) without [charge_groups]"
            )
        if defn.charge_groups:
            rounded_q = _round_charge_groups_preserving_sum(
                resname, defn.atom_names, tmpl.charges, defn.charge_groups
            )
        else:
            rounded_q = round_charges_preserving_sum(list(tmpl.charges), decimals=6)
        net_q_str = _fmt_charge(float(rounded_q.sum()), decimals=6)
        flag_note = " [RESIDUAL>0.05]" if tmpl.flagged else ""
        cg_note = ""
        if tmpl.max_cg_clamp > 0.0 or tmpl.max_cg_residual > 0.0:
            cg_note = (
                f"; max_cg_clamp_e: {tmpl.max_cg_clamp:.6f}"
                f"; max_cg_group_residual_e: {tmpl.max_cg_residual:.6f}"
            )

        lines: list[str] = [
            f"{{{resname}}} ! charge: {net_q_str}; raw_nagl_residual: {tmpl.residual:+.6f}{flag_note}{cg_note}"
        ]
        lines.append("    [atoms]")
        for idx, (aname, atype, q) in enumerate(zip(defn.atom_names, types, rounded_q), start=1):
            q_str = _fmt_charge(float(q), decimals=6)
            lines.append(f"        {idx:>3d}  {aname:<6s} {atype:<8s} {q_str:>12s}")

        lines.append("    [bonds]")
        for a_i, a_j in defn.bonds:
            lines.append(f"        {a_i:<6s}{a_j}")

        imps = typed_lib.residue_impropers.get(resname, ())
        if imps:
            lines.append("    [impropers]")
            for a_i, a_j, a_k, a_l in imps:
                lines.append(f"        {a_i:<6s}{a_j:<6s}{a_k:<6s}{a_l}")

        if defn.charge_groups:
            lines.append("    [charge_groups]")
            for grp in defn.charge_groups:
                lines.append("        " + " ".join(grp))

        if defn.head_atom is not None or defn.tail_atom is not None or resname == "POP":
            lines.append("    [connections]")
            if defn.head_atom is not None:
                lines.append(f"        head {defn.head_atom}")
            elif resname == "POP":
                lines.append("        head")
            if defn.tail_atom is not None:
                lines.append(f"        tail {defn.tail_atom}")
            elif resname == "POP":
                lines.append("        tail")

        blocks.append("\n".join(lines) + "\n")
        blocks.append(sep)

    blocks.append(opc3_body.lstrip("*- \n") if opc3_body.startswith("*---") else opc3_body)
    for ion in divalent_ions:
        blocks.append(sep)
        blocks.append(
            f"{{{ion.q_name}}}            !charge: {ion.charge:5.2f} || {ion.symbol} OPC3 divalent ion ({ion.source_offxml})\n"
            "    [atoms]\n"
            f"         1 {ion.q_name:<6s} {ion.q_name:<8s} {ion.charge:10.6f}\n"
            "    [charge_groups]\n"
            f"        {ion.q_name}\n"
        )
    return "".join(blocks)


def render_off300rc1_prm(
    typed_lib: RosemaryTypedLibrary,
    opc3_prm_path: Path,
    offxml_name: str,
    offxml_sha256: str,
    divalent_ions: Sequence[ExtractedDivalentIon] = (),
) -> str:
    """Render complete ``OFF300rc1.prm`` with Rosemary parameters, OPC3 fragments, and ligand markers."""
    opc3_secs = _parse_opc3_prm_sections(opc3_prm_path)
    opc3_type_names = {line.split()[0] for line in opc3_secs["atom_types"]}
    rosemary_type_names = {at.name for at in typed_lib.atom_types}
    if opc3_type_names & rosemary_type_names:
        raise RuntimeError(f"Atom type collision with OPC3: {opc3_type_names & rosemary_type_names}")
    div_type_names = {ion.q_name for ion in divalent_ions}
    if div_type_names & (opc3_type_names | rosemary_type_names):
        raise RuntimeError(
            f"Divalent ion type collision: {div_type_names & (opc3_type_names | rosemary_type_names)}"
        )

    header = provenance_header(
        "scripts/build_rosemary_library.py",
        details=_provenance_details(offxml_name, offxml_sha256, typed_lib),
    )
    lines: list[str] = [
        header.rstrip("\n"),
        "",
        "[options]",
        f"{'name':<31s}Q-OpenFF300rc1",
        f"{'type':<31s}AMBER",
        f"{'vdw_rule':<31s}arithmetic",
        f"{'scale_14':<31s}{SCALE_14_OPENFF:.6f}",
        f"{'coulomb_constant':<31s}{COULOMB_CONSTANT_OPENMM:.4f}",
        f"{'switch_atoms':<31s}off",
        f"{'improper_potential':<31s}periodic",
        f"{'improper_definition':<31s}explicit",
        "",
        "[atom_types]",
        "* tac              R*1        R*2     epsilon1        R*3   epsilon2&3       mass",
    ]
    for at in typed_lib.atom_types:
        eps_s = _fmt_eps(at.eps)
        eps14_s = _fmt_eps(at.eps14)
        lines.append(
            f"{at.name:<10s}{at.rmin_half:>12.6f}{0.0:>8.1f}{eps_s:>15s}"
            f"{at.rmin_half:>12.6f}{eps14_s:>15s}{at.mass:>11.6f} ! {at.element} {at.vdw_smirks_id}"
        )
    lines.extend(opc3_secs["atom_types"])
    for ion in divalent_ions:
        lines.append(
            f"{ion.q_name:<10s} {ion.rmin_half:11.6f} {0.0:10.1f} {ion.eps:12.8f} "
            f"{ion.rmin_half:10.6f} {ion.eps / 2.0:12.9f} {ion.mass:10.6f} ! {ion.symbol} {ion.vdw_id}"
        )
    lines.extend(["! Ligand vdW parameters", "! End ligand vdW parameters", ""])

    lines.extend(["[bonds]", "* i            j            k_b        r_0"])
    for ti, tj, k_b, r0 in typed_lib.bonds:
        lines.append(f"{ti:<13s}{tj:<13s}{k_b:>14.4f}{r0:>11.6f}")
    lines.extend(opc3_secs["bonds"])
    lines.extend(["! Ligand bond parameters", "! End ligand bond parameters", ""])

    lines.extend(["[angles]", "* i            j            k            k_a        theta_0"])
    for ti, tj, tk, k_a, theta0 in typed_lib.angles:
        lines.append(f"{ti:<13s}{tj:<13s}{tk:<13s}{k_a:>14.4f}{theta0:>11.4f}")
    lines.extend(opc3_secs["angles"])
    lines.extend(["! Ligand angle parameters", "! End ligand angle parameters", ""])

    lines.extend(["[torsions]", "* i            j            k            l               k_t  mult      phase   idivf"])
    for ti, tj, tk, tl, terms in typed_lib.torsions:
        n_terms = len(terms)
        for idx, term in enumerate(terms):
            is_continuation = n_terms > 1 and idx < n_terms - 1
            rmult = -float(term.periodicity) if is_continuation else float(term.periodicity)
            written_phase = (-term.phase) % 360.0 if is_continuation else (term.phase % 360.0)
            if abs(written_phase - 360.0) < 5e-4:
                written_phase = 0.0
            lines.append(
                f"{ti:<13s}{tj:<13s}{tk:<13s}{tl:<13s}"
                f"{term.k:>13.6f}{rmult:>7.1f}{written_phase:>11.3f}{term.idivf:>6.1f}"
            )
    lines.extend(["! Ligand torsion parameters", "! End ligand torsion parameters", ""])

    lines.extend(["[impropers]", "* i            j            k            l               k_i      phase"])
    for ti, tj, tk, tl, k_i, phase in typed_lib.impropers:
        lines.append(f"{ti:<13s}{tj:<13s}{tk:<13s}{tl:<13s}{k_i:>13.6f}{phase:>11.3f}")
    lines.extend(["! Ligand improper parameters", "! End ligand improper parameters", ""])

    return "\n".join(lines)


def verify_tripeptide_flanks_match(
    templates: dict[str, ChargedResidueTemplate],
    flanks_dir: Path = DEFAULT_FLANKS_DIR,
) -> None:
    """Verify ``flanks_{A,G,X}.pdb`` residue/atom names match ``OFF300rc1.lib`` under ``QRESFEP_CAP_MAP``."""
    for name in ("A", "G", "X"):
        pdb_path = flanks_dir / f"flanks_{name}.pdb"
        if not pdb_path.is_file():
            raise FileNotFoundError(f"Missing tripeptide flank template: {pdb_path}")
        by_res: dict[tuple[int, str], set[str]] = {}
        for line in pdb_path.read_text(encoding="utf-8").splitlines():
            if not line.startswith("ATOM"):
                continue
            resnum = int(line[22:26])
            resname = line[17:20].strip()
            aname = line[12:16].strip()
            if resname == "XXX":
                continue
            if resname in QRESFEP_CAP_MAP:
                target_res, amap = QRESFEP_CAP_MAP[resname]
                resname = target_res
                aname = amap.get(aname, aname)
            by_res.setdefault((resnum, resname), set()).add(aname)

        for (resnum, resname), pdb_atoms in sorted(by_res.items()):
            if resname not in templates:
                raise AssertionError(
                    f"{pdb_path.name}: residue {resname} ({resnum}) missing from OFF300rc1.lib"
                )
            lib_atoms = set(templates[resname].atom_names)
            # In flanks templates, flanking residue N lacks H or C lacks O if adjacent to XXX?
            # Verify all PDB atoms exist in the library and full residue atom sets match.
            if pdb_atoms != lib_atoms:
                raise AssertionError(
                    f"{pdb_path.name} res {resname} ({resnum}) mismatch vs OFF300rc1.lib: "
                    f"extra={pdb_atoms - lib_atoms}, missing={lib_atoms - pdb_atoms}"
                )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offxml", default=DEFAULT_ROSEMARY_OFFXML, help="Source OFFXML filename or path")
    parser.add_argument("--ions-offxml", default=DEFAULT_IONS_OFFXML, help="Source OPC3 ion OFFXML for divalent ions")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Output directory")
    parser.add_argument("--fragments-dir", type=Path, default=DEFAULT_FRAGMENTS_DIR, help="OPC3 fragments dir")
    parser.add_argument("--check", action="store_true", help="Verify existing OFF300rc1.{lib,prm} match build")
    args = parser.parse_args(argv)

    offxml_path = resolve_offxml_path(args.offxml)
    if "SOURCE_DATE_EPOCH" not in os.environ:
        os.environ["SOURCE_DATE_EPOCH"] = _offxml_release_epoch(offxml_path)
    offxml_sha256 = hashlib.sha256(offxml_path.read_bytes()).hexdigest()

    definitions = load_amber14sb_residue_definitions()
    templates = generate_protein_and_popc_templates(definitions, offxml=str(offxml_path))
    typed_lib = generate_rosemary_typed_library(
        definitions, offxml=str(offxml_path), vdw_scale_14=VDW_SCALE_14
    )
    verify_tripeptide_flanks_match(templates)

    opc3_lib_path = args.fragments_dir / "opc3.lib"
    opc3_prm_path = args.fragments_dir / "opc3.prm"
    divalent_ions = extract_opc3_divalent_ions(args.ions_offxml)
    lib_text = render_off300rc1_lib(
        templates,
        typed_lib,
        opc3_lib_path,
        offxml_path.name,
        offxml_sha256,
        divalent_ions=divalent_ions,
    )
    prm_text = render_off300rc1_prm(
        typed_lib,
        opc3_prm_path,
        offxml_path.name,
        offxml_sha256,
        divalent_ions=divalent_ions,
    )

    lib_path = args.out_dir / "OFF300rc1.lib"
    prm_path = args.out_dir / "OFF300rc1.prm"

    if args.check:
        if not lib_path.is_file() or not prm_path.is_file():
            raise FileNotFoundError(f"Missing OFF300rc1 files in {args.out_dir}")
        if lib_path.read_bytes() != lib_text.encode("utf-8"):
            raise AssertionError(f"{lib_path} is not byte-identical to reproducible build")
        if prm_path.read_bytes() != prm_text.encode("utf-8"):
            raise AssertionError(f"{prm_path} is not byte-identical to reproducible build")
        print(f"OK: {lib_path} and {prm_path} verified byte-identical ({offxml_sha256[:12]})")
        return 0

    args.out_dir.mkdir(parents=True, exist_ok=True)
    lib_path.write_text(lib_text, encoding="utf-8")
    prm_path.write_text(prm_text, encoding="utf-8")
    rep = typed_lib.report
    print(
        f"Wrote {lib_path} and {prm_path}: {len(templates)} residues, "
        f"{rep.final_classes} atom_types, {rep.bond_types} bonds, {rep.angle_types} angles, "
        f"{rep.proper_quartets} proper quartets ({rep.proper_lines} lines), {rep.improper_types} impropers"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
