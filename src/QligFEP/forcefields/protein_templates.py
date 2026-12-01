"""Capped-fragment protein and POPC residue template generation for OpenFF Rosemary.

Builds chemical graphs matching Q's reference protein/POPC ``.lib`` residue and
atom names, assigns Rosemary NAGL charges to capped fragments (``ACE-X-NME``,
``NH3+-X-NME``, ``ACE-X-COO-``, symmetric ``CYX`` disulfide dimers, and intact
zwitterionic ``POP``), strips caps, and spreads any net-charge residual
uniformly over the target residue's atoms to preserve exact integer formal
charges.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

from .registry import get_forcefield, list_forcefields

DEFAULT_ROSEMARY_OFFXML = "openff_unconstrained-3.0.0-rc1.offxml"
DEFAULT_NAGL_MODEL = "openff-gnn-am1bcc-1.0.0.pt"
RESIDUAL_FLAG_THRESHOLD = 0.05


def _default_reference_lib_path() -> Path:
    """Resolve the production AMBER protein/POPC library via the force-field registry."""
    for ff_id in list_forcefields("membrane"):
        spec = get_forcefield(ff_id)
        if spec.status == "production" and spec.supports_dna and spec.supports_popc:
            return spec.lib
    return get_forcefield(list_forcefields("membrane")[0]).lib


# Residues in the reference library that are NOT protein or POPC templates (DNA, water, ions).
_EXCLUDED_LIB_RESIDUES: frozenset[str] = frozenset(
    {
        "DA", "DA3", "DA5", "DAN",
        "DC", "DC3", "DC5", "DCN",
        "DG", "DG3", "DG5", "DGN",
        "DT", "DT3", "DT5", "DTN",
        "HOH", "CWT", "SOD", "MAG", "CHL", "ZIN", "CAL",
    }
)

# Base residue chemistry: (net_charge, formal_charges_by_atom_name, double_bonds).
# Aromatic rings are specified in Kekule form so RDKit perceives aromaticity cleanly.
_BASE_CHEMISTRY: dict[str, tuple[int, dict[str, int], tuple[tuple[str, str], ...]]] = {
    "ACE": (0, {}, (("C", "O"),)),
    "NHE": (0, {}, ()),
    "NME": (0, {}, ()),
    "ALA": (0, {}, (("C", "O"),)),
    "ARG": (1, {"NH2": 1}, (("C", "O"), ("CZ", "NH2"))),
    "ARN": (0, {}, (("C", "O"), ("CZ", "NH2"))),
    "ASH": (0, {}, (("C", "O"), ("CG", "OD1"))),
    "ASN": (0, {}, (("C", "O"), ("CG", "OD1"))),
    "ASP": (-1, {"OD2": -1}, (("C", "O"), ("CG", "OD1"))),
    "CYM": (-1, {"SG": -1}, (("C", "O"),)),
    "CYS": (0, {}, (("C", "O"),)),
    "CYX": (0, {}, (("C", "O"),)),
    "GLH": (0, {}, (("C", "O"), ("CD", "OE1"))),
    "GLN": (0, {}, (("C", "O"), ("CD", "OE1"))),
    "GLU": (-1, {"OE2": -1}, (("C", "O"), ("CD", "OE1"))),
    "GLY": (0, {}, (("C", "O"),)),
    "HID": (0, {}, (("C", "O"), ("CG", "CD2"), ("CE1", "NE2"))),
    "HIE": (0, {}, (("C", "O"), ("CG", "CD2"), ("CE1", "ND1"))),
    "HIP": (1, {"NE2": 1}, (("C", "O"), ("CG", "CD2"), ("CE1", "NE2"))),
    "HYP": (0, {}, (("C", "O"),)),
    "ILE": (0, {}, (("C", "O"),)),
    "LEU": (0, {}, (("C", "O"),)),
    "LYN": (0, {}, (("C", "O"),)),
    "LYS": (1, {"NZ": 1}, (("C", "O"),)),
    "MET": (0, {}, (("C", "O"),)),
    "PHE": (0, {}, (("C", "O"), ("CG", "CD1"), ("CE1", "CZ"), ("CD2", "CE2"))),
    "PRO": (0, {}, (("C", "O"),)),
    "SER": (0, {}, (("C", "O"),)),
    "THR": (0, {}, (("C", "O"),)),
    "TRP": (
        0,
        {},
        (("C", "O"), ("CG", "CD1"), ("CD2", "CE2"), ("CE3", "CZ3"), ("CZ2", "CH2")),
    ),
    "TYR": (0, {}, (("C", "O"), ("CG", "CD1"), ("CE1", "CZ"), ("CD2", "CE2"))),
    "VAL": (0, {}, (("C", "O"),)),
    "TPO": (-2, {"O2P": -1, "O3P": -1}, (("C", "O"), ("P", "O1P"))),
    "SEP": (-2, {"O2P": -1, "O3P": -1}, (("C", "O"), ("P", "O1P"))),
    "POP": (
        0,
        {"N31": 1, "O34": -1},
        (("C11", "O12"), ("C21", "O22"), ("P31", "O33"), ("C29", "C210")),
    ),
}


@dataclass(frozen=True)
class ResidueDefinition:
    """Topology definition of one residue parsed from Q's reference protein/POPC ``.lib``."""

    name: str
    atom_names: tuple[str, ...]
    elements: tuple[str, ...]
    bonds: tuple[tuple[str, str], ...]
    head_atom: str | None
    tail_atom: str | None
    charge_groups: tuple[tuple[str, ...], ...] = ()
    net_charge: int = 0
    formal_charges: tuple[tuple[str, int], ...] = ()
    double_bonds: tuple[tuple[str, str], ...] = ()

    @property
    def kind(self) -> str:
        """Classify residue as ``cap``, ``n_term``, ``c_term``, ``middle``, or ``lipid``."""
        if self.name == "POP":
            return "lipid"
        if self.name in ("ACE", "NHE", "NME"):
            return "cap"
        if self.head_atom is None and self.tail_atom is not None:
            return "n_term"
        if self.head_atom is not None and self.tail_atom is None:
            return "c_term"
        return "middle"


@dataclass(frozen=True)
class ChargedResidueTemplate:
    """Charged residue template ready for partition-refinement typing and `.lib` emission."""

    definition: ResidueDefinition
    raw_charges: tuple[float, ...]
    charges: tuple[float, ...]
    residual: float
    flagged: bool
    fragment_description: str

    @property
    def name(self) -> str:
        return self.definition.name

    @property
    def atom_names(self) -> tuple[str, ...]:
        return self.definition.atom_names

    @property
    def net_charge(self) -> int:
        return self.definition.net_charge


def element_from_amber_atom_name(atom_name: str) -> str:
    """Infer element symbol from a reference protein or POPC atom name."""
    first = atom_name.strip()[0].upper()
    if first in ("C", "N", "O", "H", "S", "P"):
        return first
    raise ValueError(f"Unsupported protein/POPC atom name {atom_name!r}")


def _chemistry_for_residue(resname: str) -> tuple[int, dict[str, int], tuple[tuple[str, str], ...]]:
    """Return ``(net_charge, formal_charges, double_bonds)`` for ``resname``."""
    if resname in _BASE_CHEMISTRY:
        return _BASE_CHEMISTRY[resname]
    if resname.startswith("N") and resname[1:] in _BASE_CHEMISTRY:
        base_q, base_fc, base_db = _BASE_CHEMISTRY[resname[1:]]
        fc = dict(base_fc)
        fc["N"] = fc.get("N", 0) + 1
        return base_q + 1, fc, base_db
    if resname.startswith("C") and resname[1:] in _BASE_CHEMISTRY:
        base_q, base_fc, base_db = _BASE_CHEMISTRY[resname[1:]]
        fc = dict(base_fc)
        fc["OXT"] = fc.get("OXT", 0) - 1
        return base_q - 1, fc, base_db
    raise KeyError(f"Unknown protein/POPC residue name {resname!r}")


def load_amber14sb_residue_definitions(
    lib_path: Path | None = None,
    *,
    include_phospho: bool = True,
    include_popc: bool = True,
) -> dict[str, ResidueDefinition]:
    """Parse protein and POPC residue definitions from Q's reference protein/POPC ``.lib``."""
    resolved_path = Path(lib_path) if lib_path is not None else _default_reference_lib_path()
    text = resolved_path.read_text(encoding="utf-8")
    blocks = re.split(r"(?m)^\{", text)[1:]
    definitions: dict[str, ResidueDefinition] = {}

    for block in blocks:
        resname = block.split("}", 1)[0].strip()
        if resname in _EXCLUDED_LIB_RESIDUES:
            continue
        if resname == "POP" and not include_popc:
            continue
        if resname in ("TPO", "SEP") and not include_phospho:
            continue

        atom_names: list[str] = []
        bonds: list[tuple[str, str]] = []
        head_atom: str | None = None
        tail_atom: str | None = None
        charge_groups: list[tuple[str, ...]] = []
        section: str | None = None

        for raw_line in block.splitlines():
            stripped = raw_line.strip()
            if not stripped or stripped.startswith("*") or stripped.startswith("!"):
                continue
            if stripped.startswith("["):
                section = stripped.lower()
                continue
            content = stripped.split("!", 1)[0].strip()
            if not content:
                continue
            if section == "[atoms]":
                parts = content.split()
                atom_names.append(parts[1])
            elif section == "[bonds]":
                parts = content.split()
                bonds.append((parts[0], parts[1]))
            elif section == "[connections]":
                parts = content.split()
                if len(parts) == 2:
                    if parts[0].lower() == "head":
                        head_atom = parts[1]
                    elif parts[0].lower() == "tail":
                        tail_atom = parts[1]
            elif section == "[charge_groups]":
                charge_groups.append(tuple(content.split()))

        net_q, fcharges, dbonds = _chemistry_for_residue(resname)
        elements = tuple(element_from_amber_atom_name(a) for a in atom_names)
        definitions[resname] = ResidueDefinition(
            name=resname,
            atom_names=tuple(atom_names),
            elements=elements,
            bonds=tuple(bonds),
            head_atom=head_atom,
            tail_atom=tail_atom,
            charge_groups=tuple(charge_groups),
            net_charge=net_q,
            formal_charges=tuple(sorted(fcharges.items())),
            double_bonds=dbonds,
        )

    return definitions


def build_openff_molecule_from_residues(
    residues: Sequence[str],
    definitions: dict[str, ResidueDefinition],
    *,
    disulfide_pairs: Sequence[tuple[tuple[int, str], tuple[int, str]]] = (),
    extra_bonds: Sequence[tuple[tuple[int, str], tuple[int, str]]] = (),
    coordinates: np.ndarray | None = None,
) -> tuple[object, dict[tuple[int, str], int]]:
    """Construct an OpenFF ``Molecule`` from an ordered sequence of residue templates.

    Adjacent residues are linked by a single peptide bond from ``tail_atom`` of
    residue ``i`` to ``head_atom`` of residue ``i + 1`` whenever both exist.
    Optional ``disulfide_pairs`` or ``extra_bonds`` connect arbitrary
    ``(residue_idx, atom_name)`` pairs (e.g. ``CYX`` ``SG``-``SG`` bridges).

    Returns:
        ``(openff_molecule, atom_index_map)`` where ``atom_index_map[(res_idx, atom_name)]``
        gives the 0-based atom index in ``openff_molecule``.
    """
    from openff.toolkit import Molecule
    from openff.units import unit
    from rdkit import Chem

    rw = Chem.RWMol()
    atom_map: dict[tuple[int, str], int] = {}
    prev_tail_idx: int | None = None

    for res_idx, resname in enumerate(residues):
        defn = definitions[resname]
        fcharge_map = dict(defn.formal_charges)
        double_bond_set = {frozenset(pair) for pair in defn.double_bonds}

        for aname, elem in zip(defn.atom_names, defn.elements):
            atom = Chem.Atom(elem)
            if aname in fcharge_map:
                atom.SetFormalCharge(fcharge_map[aname])
            rd_idx = rw.AddAtom(atom)
            atom_map[(res_idx, aname)] = rd_idx

        for a_name, b_name in defn.bonds:
            btype = (
                Chem.BondType.DOUBLE
                if frozenset((a_name, b_name)) in double_bond_set
                else Chem.BondType.SINGLE
            )
            rw.AddBond(atom_map[(res_idx, a_name)], atom_map[(res_idx, b_name)], btype)

        if prev_tail_idx is not None and defn.head_atom is not None:
            rw.AddBond(prev_tail_idx, atom_map[(res_idx, defn.head_atom)], Chem.BondType.SINGLE)

        prev_tail_idx = atom_map[(res_idx, defn.tail_atom)] if defn.tail_atom is not None else None

    for (r1, a1), (r2, a2) in tuple(disulfide_pairs) + tuple(extra_bonds):
        rw.AddBond(atom_map[(r1, a1)], atom_map[(r2, a2)], Chem.BondType.SINGLE)

    mol_rd = rw.GetMol()
    Chem.SanitizeMol(mol_rd)
    for atom in mol_rd.GetAtoms():
        if atom.GetNumRadicalElectrons() != 0:
            raise ValueError(
                f"Residue sequence {residues!r} left radical electrons on atom {atom.GetIdx()}"
            )

    off_mol = Molecule.from_rdkit(mol_rd, allow_undefined_stereo=True)
    if coordinates is not None:
        coords_arr = np.asarray(coordinates, dtype=float)
        if coords_arr.shape != (off_mol.n_atoms, 3):
            raise ValueError(
                f"Expected coordinates shape {(off_mol.n_atoms, 3)}, got {coords_arr.shape}"
            )
        off_mol.add_conformer(coords_arr * unit.angstrom)
    return off_mol, atom_map


def _fragment_spec_for_residue(
    defn: ResidueDefinition,
) -> tuple[tuple[str, ...], int, tuple[tuple[tuple[int, str], tuple[int, str]], ...], str]:
    """Return ``(fragment_residues, target_idx, disulfides, label)`` for ``defn``."""
    name = defn.name
    if name == "POP":
        return ("POP",), 0, (), "POP (intact zwitterion)"
    if name == "ACE":
        return ("ACE", "ALA", "NME"), 0, (), "ACE-ALA-NME (ACE)"
    if name == "NME":
        return ("ACE", "ALA", "NME"), 2, (), "ACE-ALA-NME (NME)"
    if name == "NHE":
        return ("ACE", "ALA", "NHE"), 2, (), "ACE-ALA-NHE (NHE)"
    if name == "CYX":
        return (
            ("ACE", "CYX", "NME", "ACE", "CYX", "NME"),
            1,
            (((1, "SG"), (4, "SG")),),
            "(ACE-CYX-NME)2 disulfide dimer",
        )
    if name == "NCYX":
        return (
            ("NCYX", "NME", "NCYX", "NME"),
            0,
            (((0, "SG"), (2, "SG")),),
            "(NCYX-NME)2 disulfide dimer",
        )
    if name == "CCYX":
        return (
            ("ACE", "CCYX", "ACE", "CCYX"),
            1,
            (((1, "SG"), (3, "SG")),),
            "(ACE-CCYX)2 disulfide dimer",
        )
    if defn.kind == "middle":
        return ("ACE", name, "NME"), 1, (), f"ACE-{name}-NME"
    if defn.kind == "n_term":
        return (name, "NME"), 0, (), f"{name}-NME"
    if defn.kind == "c_term":
        return ("ACE", name), 1, (), f"ACE-{name}"
    raise ValueError(f"Cannot determine capped fragment for residue {name!r} (kind={defn.kind!r})")


def _assign_rosemary_nagl_charges(
    off_mol: object,
    ff: object,
) -> np.ndarray:
    """Assign Rosemary charges via ``Interchange.from_smirnoff`` (respects offxml charge handler)."""
    from openff.interchange import Interchange
    from openff.toolkit import Topology
    from openff.units import unit

    ic = Interchange.from_smirnoff(ff, Topology.from_molecules([off_mol]))
    elec = ic["Electrostatics"]
    charges = np.zeros(off_mol.n_atoms, dtype=float)
    for key, val in elec.charges.items():
        charges[key.atom_indices[0]] = float(val.m_as(unit.elementary_charge))
    return charges


def spread_residual_uniformly(raw_charges: Sequence[float], target_charge: int) -> tuple[tuple[float, ...], float]:
    """Shift ``raw_charges`` uniformly so their sum equals exact integer ``target_charge``.

    Returns:
        ``(adjusted_charges, residual)`` where ``residual = sum(raw_charges) - target_charge``.
    """
    arr = np.asarray(raw_charges, dtype=float)
    raw_sum = float(arr.sum())
    residual = raw_sum - float(target_charge)
    adjusted = arr - (residual / float(len(arr)))
    # Absorb floating-point ULP drift on the first atom so float sum == target_charge cleanly.
    drift = float(adjusted.sum()) - float(target_charge)
    adjusted[0] -= drift
    return tuple(float(q) for q in adjusted), residual


def generate_protein_and_popc_templates(
    definitions: dict[str, ResidueDefinition] | None = None,
    *,
    offxml: str = DEFAULT_ROSEMARY_OFFXML,
    residue_names: Iterable[str] | None = None,
    residual_threshold: float = RESIDUAL_FLAG_THRESHOLD,
) -> dict[str, ChargedResidueTemplate]:
    """Charge every protein and POPC residue template using Rosemary NAGL.

    Uses ``Interchange.from_smirnoff(ForceField(offxml), ...)`` on capped fragments
    (``ACE-X-NME``, ``NH3+-X-NME``, ``ACE-X-COO-``, symmetric ``CYX`` disulfide
    dimers, and intact zwitterionic ``POP``), strips caps, and spreads any
    residual uniformly over each residue's atoms to exact integer net charge.
    """
    from openff.toolkit import ForceField

    if definitions is None:
        definitions = load_amber14sb_residue_definitions()

    ff = ForceField(offxml)
    selected = list(definitions.keys()) if residue_names is None else list(residue_names)

    # Cache fragment charges when multiple templates share the same fragment (e.g. ACE/ALA/NME).
    fragment_cache: dict[tuple[tuple[str, ...], tuple], np.ndarray] = {}
    templates: dict[str, ChargedResidueTemplate] = {}

    for resname in selected:
        defn = definitions[resname]
        frag_res, target_idx, disulfides, label = _fragment_spec_for_residue(defn)
        cache_key = (frag_res, disulfides)

        off_mol, atom_map = build_openff_molecule_from_residues(
            frag_res,
            definitions,
            disulfide_pairs=disulfides,
        )
        if cache_key not in fragment_cache:
            fragment_cache[cache_key] = _assign_rosemary_nagl_charges(off_mol, ff)
        frag_charges = fragment_cache[cache_key]

        raw_q = tuple(float(frag_charges[atom_map[(target_idx, aname)]]) for aname in defn.atom_names)
        adj_q, residual = spread_residual_uniformly(raw_q, defn.net_charge)
        templates[resname] = ChargedResidueTemplate(
            definition=defn,
            raw_charges=raw_q,
            charges=adj_q,
            residual=residual,
            flagged=abs(residual) > residual_threshold,
            fragment_description=label,
        )

    return templates
