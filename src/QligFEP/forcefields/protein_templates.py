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
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

from .registry import get_forcefield, list_forcefields
from .smirnoff_q import round_charges_preserving_sum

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
    max_cg_clamp: float = 0.0
    max_cg_residual: float = 0.0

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


DEFAULT_MAX_CG_ATOM_CLAMP = 0.01
DEFAULT_MAX_CG_RESIDUAL = 0.25
_POP_SN1_BOUNDARY_ATOMS: tuple[str, ...] = ("C12", "H2R", "H2S")
_POP_SN2_BOUNDARY_ATOMS: tuple[str, ...] = ("C22", "H22R", "H22S")


def optimize_popc_charge_groups(defn: ResidueDefinition) -> ResidueDefinition:
    """Shift POP ester alpha-CH2 atoms (C12H2, C22H2) into the headgroup/ester group.

    Moving ``C12 H2R H2S`` from the sn-1 chain and ``C22 H22R H22S`` from the sn-2
    chain into group 0 gives a ``[44, 43, 47]`` partition that keeps the sn-1
    (``C13..C116``) and sn-2 (``C23..C218``) hydrocarbon tails neutral and cuts
    per-atom NAGL charge clamping compared with ``[38, 46, 50]``.
    """
    if defn.name != "POP" or len(defn.charge_groups) != 3:
        return defn
    head, sn1, sn2 = defn.charge_groups
    sn1_move = tuple(a for a in _POP_SN1_BOUNDARY_ATOMS if a in sn1)
    sn2_move = tuple(a for a in _POP_SN2_BOUNDARY_ATOMS if a in sn2)
    if len(sn1_move) != len(_POP_SN1_BOUNDARY_ATOMS) or len(sn2_move) != len(_POP_SN2_BOUNDARY_ATOMS):
        return defn
    move_set = set(sn1_move) | set(sn2_move)
    new_head = tuple(head) + sn1_move + sn2_move
    new_sn1 = tuple(a for a in sn1 if a not in move_set)
    new_sn2 = tuple(a for a in sn2 if a not in move_set)
    return replace(defn, charge_groups=(new_head, new_sn1, new_sn2))


def enforce_charge_group_neutrality(
    raw_charges: Sequence[float],
    atom_names: Sequence[str],
    charge_groups: Sequence[Sequence[str]],
    target_charge: int,
    *,
    max_per_atom_clamp: float = DEFAULT_MAX_CG_ATOM_CLAMP,
    max_group_residual: float = DEFAULT_MAX_CG_RESIDUAL,
    decimals: int = 6,
) -> tuple[tuple[float, ...], float, float]:
    """Redistribute per-charge-group residuals uniformly and round preserving exact integer sums.

    Returns:
        ``(adjusted_charges, max_per_atom_clamp_applied, max_group_residual_seen)``
    """
    if not charge_groups:
        raise RuntimeError("charge_groups must be non-empty when enforcing per-group neutrality")
    if len(raw_charges) != len(atom_names):
        raise ValueError(
            f"raw_charges length ({len(raw_charges)}) != atom_names length ({len(atom_names)})"
        )

    expected_atoms = set(atom_names)
    seen_atoms: set[str] = set()
    for idx, grp in enumerate(charge_groups):
        if not grp:
            raise RuntimeError(f"Charge group {idx} is empty")
        for aname in grp:
            if aname not in expected_atoms:
                raise RuntimeError(f"Charge group {idx} references unknown atom {aname!r}")
            if aname in seen_atoms:
                raise RuntimeError(f"Atom {aname!r} appears in multiple charge groups")
            seen_atoms.add(aname)
    if seen_atoms != expected_atoms:
        missing = sorted(expected_atoms - seen_atoms)
        raise RuntimeError(f"Charge groups omit {len(missing)} atom(s): {missing[:10]}")

    raw_by_atom = dict(zip(atom_names, (float(q) for q in raw_charges)))
    adj_by_atom: dict[str, float] = {}
    max_atom_shift = 0.0
    max_grp_res = 0.0
    group_target_sum = 0

    for idx, grp in enumerate(charge_groups):
        grp_raw = [raw_by_atom[a] for a in grp]
        grp_raw_sum = float(sum(grp_raw))
        grp_target = int(round(grp_raw_sum))
        grp_res = grp_raw_sum - float(grp_target)
        per_atom_shift = abs(grp_res) / float(len(grp))
        if abs(grp_res) > max_group_residual or per_atom_shift > max_per_atom_clamp:
            raise RuntimeError(
                f"Charge group {idx} residual {grp_res:+.6f} e "
                f"({per_atom_shift:.6f} e/atom across {len(grp)} atoms) exceeds bounds "
                f"(max_group_residual={max_group_residual}, max_per_atom_clamp={max_per_atom_clamp})"
            )
        grp_uniform, _ = spread_residual_uniformly(grp_raw, grp_target)
        grp_rounded = round_charges_preserving_sum(np.asarray(grp_uniform, dtype=float), decimals=decimals)
        if abs(float(grp_rounded.sum()) - float(grp_target)) > 1e-6:
            raise RuntimeError(
                f"Charge group {idx} failed exact integer sum after rounding: "
                f"{float(grp_rounded.sum()):.6f} != {grp_target}"
            )
        for aname, q_adj in zip(grp, grp_rounded):
            q_val = float(q_adj)
            adj_by_atom[aname] = q_val
            max_atom_shift = max(max_atom_shift, abs(q_val - raw_by_atom[aname]))
        max_grp_res = max(max_grp_res, abs(grp_res))
        group_target_sum += grp_target

    if group_target_sum != target_charge:
        raise RuntimeError(
            f"Sum of charge-group integer targets ({group_target_sum}) != residue net_charge ({target_charge})"
        )

    adjusted = tuple(adj_by_atom[a] for a in atom_names)
    return adjusted, max_atom_shift, max_grp_res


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
    residual uniformly over each residue's atoms (or per charge group when
    ``charge_groups`` are defined) to exact integer net charge.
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
        defn = optimize_popc_charge_groups(definitions[resname])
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
        if defn.charge_groups:
            residual = float(sum(raw_q)) - float(defn.net_charge)
            adj_q, max_cg_clamp, max_cg_res = enforce_charge_group_neutrality(
                raw_q,
                defn.atom_names,
                defn.charge_groups,
                defn.net_charge,
            )
        else:
            if len(defn.atom_names) > 40:
                raise RuntimeError(
                    f"Residue {resname!r} has {len(defn.atom_names)} atoms (>40) without [charge_groups]"
                )
            adj_q, residual = spread_residual_uniformly(raw_q, defn.net_charge)
            max_cg_clamp = 0.0
            max_cg_res = 0.0
        templates[resname] = ChargedResidueTemplate(
            definition=defn,
            raw_charges=raw_q,
            charges=adj_q,
            residual=residual,
            flagged=abs(residual) > residual_threshold,
            fragment_description=label,
            max_cg_clamp=max_cg_clamp,
            max_cg_residual=max_cg_res,
        )

    return templates
