#!/usr/bin/env python3
"""Programmatically extract OPC3 water and monovalent ion fragments from OpenFF Rosemary.

Reads ``openff-3.0.0-rc1.offxml`` via ``openff.toolkit.ForceField`` and
``openff.interchange.Interchange`` (never hand-typing force-field constants) and
writes Q library/parameter fragments for FF-09 assembly:

- ``src/QligFEP/FF/fragments/opc3.lib``: ``{HOH}`` (solvent), ``{CWT}``
  (co-alchemical solute counter-water), and the 9 monovalent ions
  (``LIT``, ``SOD``, ``POT``, ``RUB``, ``CES``, ``FLU``, ``CHL``, ``BRM``, ``IOD``).
- ``src/QligFEP/FF/fragments/opc3.prm``: ``[options]``, ``[atom_types]``,
  ``[bonds]`` (both O-H and H-H for SETTLE), and ``[angles]``.

Run with the OpenFF environment (e.g. ``openff_q``)::

    PYTHONPATH=src python scripts/build_opc3_fragments.py
"""

from __future__ import annotations

import argparse
import hashlib
import math
import sys
from dataclasses import dataclass
from pathlib import Path

from openff.interchange import Interchange
from openff.toolkit import ForceField, Molecule, Topology
from openff.units import unit

try:
    import openforcefields
except ImportError:  # pragma: no cover - optional if custom --offxml path is given
    openforcefields = None

try:
    import openff.interchange as _off_ic
    import openff.nagl as _off_nagl
    import openff.toolkit as _off_tk
except ImportError:  # pragma: no cover
    _off_tk = None
    _off_ic = None
    _off_nagl = None


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from QligFEP.provenance import is_comment, provenance_header  # noqa: E402

DEFAULT_OFFXML = "openff-3.0.0-rc1.offxml"
DEFAULT_OUT_DIR = SRC_DIR / "QligFEP" / "FF" / "fragments"

# Rigid-water placeholder harmonic constants for Q .prm (SETTLE replaces HOH
# bonds and zeroes HOH angles in qdyn; CWT keeps rigid-water geometry via SHAKE).
RIGID_WATER_K_BOND = 1106.0
RIGID_WATER_K_ANGLE = 200.0
OPC3_DENSITY_A3 = 0.0335  # Q default bulk water number density (molecules / A^3)
COULOMB_CONSTANT_OPENMM = 332.0637  # Decision D3: matches OpenMM & qdyn born_ke
SCALE_14_OPENFF = 0.833333  # Decision D3: OpenFF 1-4 electrostatic scale 1/1.2

# Canonical mapping from Rosemary monovalent ion SMILES to Q 3-letter residue/atom/type names.
# Na+ -> SOD and Cl- -> CHL match pdb_to_amber.ION_RENAME, qresfep, and Q's AMBER library;
# K+ -> POT matches alascan_cli / migration plan; Li+, Rb+, Cs+, F-, Br-, I- avoid collisions
# with amino acids and halogen ligand atom types (F, Br, I).
ROSEMARY_MONOVALENT_IONS: tuple[tuple[str, str, str], ...] = (
    ("Li+", "[Li+]", "LIT"),
    ("Na+", "[Na+]", "SOD"),
    ("K+", "[K+]", "POT"),
    ("Rb+", "[Rb+]", "RUB"),
    ("Cs+", "[Cs+]", "CES"),
    ("F-", "[F-]", "FLU"),
    ("Cl-", "[Cl-]", "CHL"),
    ("Br-", "[Br-]", "BRM"),
    ("I-", "[I-]", "IOD"),
)


@dataclass(frozen=True)
class ExtractedWater:
    """OPC3 water parameters extracted from an OpenFF force field via Interchange."""

    q_O: float
    q_H: float
    r_OH: float
    r_HH: float
    angle_HOH: float
    angle_HHO: float
    o_rmin_half: float
    o_eps: float
    o_mass: float
    h_rmin_half: float
    h_eps: float
    h_mass: float
    o_vdw_id: str
    h_vdw_id: str


@dataclass(frozen=True)
class ExtractedIon:
    """Monatomic ion parameters extracted from an OpenFF force field via Interchange."""

    symbol: str
    smiles: str
    q_name: str
    charge: float
    mass: float
    rmin_half: float
    sigma: float
    eps: float
    vdw_id: str
    charge_id: str


def resolve_offxml_path(offxml_name: str) -> Path:
    """Locate ``offxml_name`` on disk and return its path."""
    direct = Path(offxml_name)
    if direct.is_file():
        return direct.resolve()
    if openforcefields is not None:
        base = Path(openforcefields.__file__).resolve().parent
        matches = list(base.rglob(offxml_name))
        if matches:
            return matches[0].resolve()
    raise FileNotFoundError(f"Could not locate OFFXML file {offxml_name!r}")


def _extract_particle_masses(interchange: Interchange) -> list[float]:
    """Read atomic masses (Da) from Interchange's OpenMM export."""
    import openmm

    omm_sys = interchange.to_openmm(combine_nonbonded_forces=False)
    return [
        float(omm_sys.getParticleMass(idx).value_in_unit(openmm.unit.dalton))
        for idx in range(omm_sys.getNumParticles())
    ]


def extract_opc3_water(ff: ForceField) -> ExtractedWater:
    """Extract OPC3 water geometry, charges, LJ, and masses via Interchange."""
    wat = Molecule.from_smiles("O")
    wat.generate_conformers(n_conformers=1)
    ic = Interchange.from_smirnoff(ff, Topology.from_molecules([wat]))

    # Atom indices from SMILES "O": 0 = O, 1 = H1, 2 = H2
    o_idx = [i for i, a in enumerate(wat.atoms) if a.atomic_number == 8][0]
    h_idxs = [i for i, a in enumerate(wat.atoms) if a.atomic_number == 1]
    if len(h_idxs) != 2:
        raise RuntimeError(f"Expected 2 hydrogens in water molecule, got {h_idxs}")

    elec = ic["Electrostatics"]
    q_by_idx = {key.atom_indices[0]: val.m_as(unit.elementary_charge) for key, val in elec.charges.items()}
    q_O = float(q_by_idx[o_idx])
    q_H1 = float(q_by_idx[h_idxs[0]])
    q_H2 = float(q_by_idx[h_idxs[1]])
    if abs(q_H1 - q_H2) > 1e-12:
        raise RuntimeError(f"Asymmetric water hydrogen charges: {q_H1} vs {q_H2}")
    if abs(q_O + 2.0 * q_H1) > 1e-12:
        raise RuntimeError(f"Non-neutral water charges: q_O={q_O}, q_H={q_H1}")

    vdw = ic["vdW"]
    o_pot_key = vdw.key_map[next(k for k in vdw.key_map if k.atom_indices == (o_idx,))]
    h_pot_key = vdw.key_map[next(k for k in vdw.key_map if k.atom_indices == (h_idxs[0],))]
    o_pot = vdw.potentials[o_pot_key]
    h_pot = vdw.potentials[h_pot_key]

    sigma_to_rmin_half = (2.0 ** (1.0 / 6.0)) / 2.0
    o_sigma = float(o_pot.parameters["sigma"].m_as(unit.angstrom))
    o_rmin_half = o_sigma * sigma_to_rmin_half
    o_eps = float(o_pot.parameters["epsilon"].m_as(unit.kilocalorie_per_mole))

    h_eps = float(h_pot.parameters["epsilon"].m_as(unit.kilocalorie_per_mole))
    if h_eps != 0.0:
        raise RuntimeError(f"Expected zero LJ epsilon on OPC3 H for SOLVENT_SPC, got {h_eps}")
    # Q prep.f90:set_solvent_type requires both avdw(:)==0 (R*) and bvdw(:)==0 (eps) for SOLVENT_SPC.
    h_rmin_half = 0.0

    cons = ic["Constraints"]
    r_OH_vals: list[float] = []
    r_HH_vals: list[float] = []
    for bond_key, pot_key in cons.key_map.items():
        dist = float(cons.potentials[pot_key].parameters["distance"].m_as(unit.angstrom))
        pair = set(bond_key.atom_indices)
        if pair == {o_idx, h_idxs[0]} or pair == {o_idx, h_idxs[1]}:
            r_OH_vals.append(dist)
        elif pair == {h_idxs[0], h_idxs[1]}:
            r_HH_vals.append(dist)
    if len(r_OH_vals) != 2 or abs(r_OH_vals[0] - r_OH_vals[1]) > 1e-12 or len(r_HH_vals) != 1:
        raise RuntimeError(f"Unexpected water constraints: O-H={r_OH_vals}, H-H={r_HH_vals}")

    r_OH = r_OH_vals[0]
    r_HH = r_HH_vals[0]
    if r_HH >= 2.0 * r_OH:
        raise RuntimeError(f"Invalid triangle geometry for SETTLE: r_OH={r_OH}, r_HH={r_HH}")

    angle_HOH = math.degrees(2.0 * math.asin(r_HH / (2.0 * r_OH)))
    angle_HHO = (180.0 - angle_HOH) / 2.0

    masses = _extract_particle_masses(ic)
    o_mass = masses[o_idx]
    h_mass = masses[h_idxs[0]]

    return ExtractedWater(
        q_O=q_O,
        q_H=q_H1,
        r_OH=r_OH,
        r_HH=r_HH,
        angle_HOH=angle_HOH,
        angle_HHO=angle_HHO,
        o_rmin_half=o_rmin_half,
        o_eps=o_eps,
        o_mass=o_mass,
        h_rmin_half=h_rmin_half,
        h_eps=h_eps,
        h_mass=h_mass,
        o_vdw_id=str(o_pot_key.id),
        h_vdw_id=str(h_pot_key.id),
    )


def extract_rosemary_ions(ff: ForceField) -> tuple[ExtractedIon, ...]:
    """Extract all 9 monovalent OPC3 ions from ``ff`` via Interchange."""
    sigma_to_rmin_half = (2.0 ** (1.0 / 6.0)) / 2.0
    extracted: list[ExtractedIon] = []
    for symbol, smiles, q_name in ROSEMARY_MONOVALENT_IONS:
        mol = Molecule.from_smiles(smiles)
        ic = Interchange.from_smirnoff(ff, Topology.from_molecules([mol]))
        elec = ic["Electrostatics"]
        _, q_val = next(iter(elec.charges.items()))
        charge = float(q_val.m_as(unit.elementary_charge))
        charge_pot_key = next(iter(elec.key_map.values()))

        vdw = ic["vdW"]
        vdw_key, vdw_pot_key = next(iter(vdw.key_map.items()))
        vdw_pot = vdw.potentials[vdw_pot_key]
        sigma = float(vdw_pot.parameters["sigma"].m_as(unit.angstrom))
        rmin_half = sigma * sigma_to_rmin_half
        eps = float(vdw_pot.parameters["epsilon"].m_as(unit.kilocalorie_per_mole))
        mass = _extract_particle_masses(ic)[0]

        extracted.append(
            ExtractedIon(
                symbol=symbol,
                smiles=smiles,
                q_name=q_name,
                charge=charge,
                mass=mass,
                rmin_half=rmin_half,
                sigma=sigma,
                eps=eps,
                vdw_id=str(vdw_pot_key.id),
                charge_id=str(charge_pot_key.id),
            )
        )

    # Verify we captured every ionslm-126-opc3 parameter bundled in the OFFXML.
    expected_ids = {p.smirks for p in ff["vdW"].parameters if "ionslm-126-opc3" in p.id}
    covered_ids = {ion.vdw_id for ion in extracted}
    if expected_ids != covered_ids:
        raise RuntimeError(
            f"Mismatch between OFFXML opc3 ions ({sorted(expected_ids)}) "
            f"and extracted ions ({sorted(covered_ids)})"
        )
    return tuple(extracted)


def _provenance_details(offxml_name: str, offxml_sha256: str) -> dict[str, object]:
    nagl_model = "none (LibraryCharges only for water/ions)"
    details: dict[str, object] = {
        "ForceField": offxml_name,
        "OFFXML_SHA256": offxml_sha256,
        "Toolkit": getattr(_off_tk, "__version__", "unknown"),
        "Interchange": getattr(_off_ic, "__version__", "unknown"),
        "NAGL": getattr(_off_nagl, "__version__", "unknown"),
        "NAGL_Model": nagl_model,
    }
    return details


def render_opc3_lib(
    water: ExtractedWater,
    ions: tuple[ExtractedIon, ...],
    offxml_name: str,
    offxml_sha256: str,
) -> str:
    """Render ``opc3.lib`` containing HOH, CWT, and the 9 monovalent ions."""
    header = provenance_header(
        "scripts/build_opc3_fragments.py",
        details=_provenance_details(offxml_name, offxml_sha256),
    )
    sep = "*--------------------------------------------------------------------------------\n"
    blocks: list[str] = [header, sep]

    blocks.append(
        f"{{HOH}} !OPC3 water ({offxml_name})\n"
        "    [info]\n"
        "        solvent 1\n"
        f"        density {OPC3_DENSITY_A3:.4f}\n"
        "    [atoms]\n"
        f"         1 O       OW        {water.q_O:10.6f}\n"
        f"         2 H1      HW        {water.q_H:10.6f}\n"
        f"         3 H2      HW        {water.q_H:10.6f}\n"
        "    [bonds]\n"
        "       O    H1\n"
        "       O    H2\n"
        "       H1   H2 !for SETTLE/SHAKE\n"
    )
    blocks.append(sep)
    blocks.append(
        f"{{CWT}} !Co-alchemical counter-water (OPC3 geometry, {offxml_name}); no `solvent 1` flag so qprep treats it as solute\n"
        "    [atoms]\n"
        f"         1 O       OW        {water.q_O:10.6f}\n"
        f"         2 H1      HW        {water.q_H:10.6f}\n"
        f"         3 H2      HW        {water.q_H:10.6f}\n"
        "    [bonds]\n"
        "       O    H1\n"
        "       O    H2\n"
        "       H1   H2 !for SETTLE/SHAKE\n"
        "    [charge_groups]\n"
        "        O  H1  H2\n"
    )
    for ion in ions:
        blocks.append(sep)
        blocks.append(
            f"{{{ion.q_name}}}            !charge: {ion.charge:5.2f} || {ion.symbol} OPC3 monovalent ion ({offxml_name})\n"
            "    [atoms]\n"
            f"         1 {ion.q_name:<6s} {ion.q_name:<8s} {ion.charge:10.6f}\n"
            "    [charge_groups]\n"
            f"        {ion.q_name}\n"
        )
    return "".join(blocks)


def render_opc3_prm(
    water: ExtractedWater,
    ions: tuple[ExtractedIon, ...],
    offxml_name: str,
    offxml_sha256: str,
) -> str:
    """Render ``opc3.prm`` containing [options], [atom_types], [bonds], and [angles]."""
    header = provenance_header(
        "scripts/build_opc3_fragments.py",
        details=_provenance_details(offxml_name, offxml_sha256),
    )
    lines: list[str] = [
        header,
        "[options]",
        "name                           Q-OpenFF-OPC3-fragments",
        "type                           AMBER",
        "vdw_rule                       arithmetic",
        f"scale_14                       {SCALE_14_OPENFF:.6f}",
        f"coulomb_constant               {COULOMB_CONSTANT_OPENMM:.4f}",
        "switch_atoms                   off",
        "improper_potential             periodic",
        "improper_definition            explicit",
        "",
        "[atom_types]",
        "* tac              R*1        R*2     epsilon1        R*3   epsilon2&3       mass",
        f"{'HW':<10s} {water.h_rmin_half:11.6f} {0.0:10.1f} {water.h_eps:12.8f} {water.h_rmin_half:10.6f} {water.h_eps / 2.0:12.9f} {water.h_mass:10.6f} ! epsilon=0 in OFFXML -> R*=0 for Q SOLVENT_SPC",
        f"{'OW':<10s} {water.o_rmin_half:11.6f} {0.0:10.1f} {water.o_eps:12.8f} {water.o_rmin_half:10.6f} {water.o_eps / 2.0:12.9f} {water.o_mass:10.6f}",
    ]
    for ion in ions:
        lines.append(
            f"{ion.q_name:<10s} {ion.rmin_half:11.6f} {0.0:10.1f} {ion.eps:12.8f} "
            f"{ion.rmin_half:10.6f} {ion.eps / 2.0:12.9f} {ion.mass:10.6f} ! {ion.symbol}"
        )

    lines.extend(
        [
            "",
            "[bonds]",
            "* i            j            k_b        r_0",
            f"{'HW':<12s} {'HW':<12s} {RIGID_WATER_K_BOND:8.1f} {water.r_HH:10.6f} ! H-H constraint for SETTLE",
            f"{'HW':<12s} {'OW':<12s} {RIGID_WATER_K_BOND:8.1f} {water.r_OH:10.6f} ! O-H constraint for SETTLE",
            "",
            "[angles]",
            "* i            j            k            k_a        theta_0",
            f"{'HW':<12s} {'HW':<12s} {'OW':<12s} {0.0:8.1f} {water.angle_HHO:10.6f} ! closed-triangle H-H-O (k=0)",
            f"{'HW':<12s} {'OW':<12s} {'HW':<12s} {RIGID_WATER_K_ANGLE:8.1f} {water.angle_HOH:10.6f}",
            "",
        ]
    )
    return "\n".join(lines)


def _strip_variable_provenance(text: str) -> list[str]:
    """Return non-timestamp/non-git-status lines for reproducibility comparison."""
    kept: list[str] = []
    for line in text.splitlines():
        if is_comment(line) and (
            line.startswith("* Generated :") or line.startswith("* Date      :")
        ):
            continue
        kept.append(line)
    return kept


def verify_water_model_matches(water: ExtractedWater, ions: tuple[ExtractedIon, ...]) -> None:
    """Assert ``QligFEP.forcefields.water_models.OPC3`` matches extracted values."""
    from QligFEP.forcefields.water_models import get_water_model

    wm = get_water_model("OPC3")
    if abs(wm.q_O - water.q_O) > 1e-6 or abs(wm.q_H - water.q_H) > 1e-6:
        raise AssertionError(f"WaterModel OPC3 charges mismatch: {wm.q_O}/{wm.q_H} vs {water.q_O}/{water.q_H}")
    if abs(wm.r_OH - water.r_OH) > 1e-6 or abs(wm.r_HH - water.r_HH) > 1e-6:
        raise AssertionError(f"WaterModel OPC3 bonds mismatch: {wm.r_OH}/{wm.r_HH} vs {water.r_OH}/{water.r_HH}")
    if abs(wm.angle_HOH - water.angle_HOH) > 1e-5:
        raise AssertionError(f"WaterModel OPC3 angle mismatch: {wm.angle_HOH} vs {water.angle_HOH}")
    if abs(wm.o_lj["r_star"] - water.o_rmin_half) > 1e-6 or abs(wm.o_lj["eps"] - water.o_eps) > 1e-6:
        raise AssertionError("WaterModel OPC3 O LJ mismatch")
    if wm.h_lj["r_star"] != 0.0 or wm.h_lj["eps"] != 0.0:
        raise AssertionError("WaterModel OPC3 H LJ must be 0.0 for SOLVENT_SPC")
    if set(wm.ions.keys()) != {ion.symbol for ion in ions}:
        raise AssertionError(f"WaterModel OPC3 ion keys mismatch: {set(wm.ions.keys())}")
    for ion in ions:
        entry = wm.ions[ion.symbol]
        if entry.q_name != ion.q_name:
            raise AssertionError(f"Ion {ion.symbol} q_name mismatch: {entry.q_name} vs {ion.q_name}")
        if abs(entry.charge - ion.charge) > 1e-8:
            raise AssertionError(f"Ion {ion.symbol} charge mismatch")
        if abs((entry.r_star or 0.0) - ion.rmin_half) > 1e-6 or abs((entry.eps or 0.0) - ion.eps) > 1e-6:
            raise AssertionError(f"Ion {ion.symbol} LJ mismatch")
        if abs(entry.mass - ion.mass) > 1e-5:
            raise AssertionError(f"Ion {ion.symbol} mass mismatch")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offxml", default=DEFAULT_OFFXML, help="Source OFFXML filename or path")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Output directory for opc3.{lib,prm}")
    parser.add_argument("--check", action="store_true", help="Verify existing fragments and WaterModel without writing")
    args = parser.parse_args(argv)

    offxml_path = resolve_offxml_path(args.offxml)
    offxml_sha256 = hashlib.sha256(offxml_path.read_bytes()).hexdigest()
    ff = ForceField(str(offxml_path))

    water = extract_opc3_water(ff)
    ions = extract_rosemary_ions(ff)

    lib_text = render_opc3_lib(water, ions, offxml_path.name, offxml_sha256)
    prm_text = render_opc3_prm(water, ions, offxml_path.name, offxml_sha256)

    lib_path = args.out_dir / "opc3.lib"
    prm_path = args.out_dir / "opc3.prm"

    if args.check:
        if not lib_path.is_file() or not prm_path.is_file():
            raise FileNotFoundError(f"Missing fragment files in {args.out_dir}")
        if _strip_variable_provenance(lib_path.read_text()) != _strip_variable_provenance(lib_text):
            raise AssertionError(f"{lib_path} differs from generated output")
        if _strip_variable_provenance(prm_path.read_text()) != _strip_variable_provenance(prm_text):
            raise AssertionError(f"{prm_path} differs from generated output")
        verify_water_model_matches(water, ions)
        print(f"OK: {lib_path}, {prm_path}, and water_models.OPC3 match {offxml_path.name} ({offxml_sha256[:12]})")
        return 0

    args.out_dir.mkdir(parents=True, exist_ok=True)
    lib_path.write_text(lib_text, encoding="utf-8")
    prm_path.write_text(prm_text, encoding="utf-8")
    print(f"Wrote {lib_path} and {prm_path} from {offxml_path.name} (sha256={offxml_sha256})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
