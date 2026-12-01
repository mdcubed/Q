"""Deterministic partition-refinement atom typing for OpenFF Rosemary protein/POPC libraries.

Starts from ``(element, vdW_SMIRKS_id, sigma, epsilon)`` equivalence classes over a
comprehensive capped-dipeptide, terminal, disulfide-dimer, and POPC coverage set,
and iteratively splits classes until every Q parameter lookup key maps uniquely to a
single OpenFF parameter:

- Bonds: unordered pair ``{ti, tj}``
- Angles: symmetric triple ``(ti, tj, tk) ~ (tk, tj, ti)``
- Proper torsions: symmetric quartet ``(ti, tj, tk, tl) ~ (tl, tk, tj, ti)``
- Improper torsions: unordered multiset ``{ti, tj, tk, tl}`` (matching ``qprep`` ``impcode``)

Type names are assigned deterministically as uppercase ``R`` + base36 (``<= 8`` chars,
``^[A-Z][A-Z0-9]{0,7}$``), disjoint from OPC3 water/ion type names.
"""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Hashable, Iterable, Sequence

from .protein_templates import (
    DEFAULT_ROSEMARY_OFFXML,
    ResidueDefinition,
    _fragment_spec_for_residue,
    build_openff_molecule_from_residues,
)

# OPC3 water/ion type names in src/QligFEP/FF/fragments/opc3.prm that generated
# protein/POPC types must never collide with.
RESERVED_OPC3_TYPE_NAMES: frozenset[str] = frozenset(
    {"HW", "OW", "LIT", "SOD", "POT", "RUB", "CES", "FLU", "CHL", "BRM", "IOD"}
)

TYPE_NAME_REGEX = re.compile(r"^[A-Z][A-Z0-9]{0,7}$")
_BASE36 = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
Q_MAX_SHRT = 32767
Q_MAX_TOR_TERMS = 10


@dataclass(frozen=True)
class AtomTypeDefinition:
    """Lennard-Jones and mass definition of one generated Rosemary atom type."""

    name: str
    element: str
    vdw_smirks_id: str
    rmin_half: float
    eps: float
    eps14: float
    mass: float


@dataclass(frozen=True)
class ProperTermSpec:
    """One Fourier term of a proper torsion in OpenFF ``k * (1 + cos(n*phi - phase)) / idivf`` form."""

    k: float
    periodicity: int
    phase: float
    idivf: float


@dataclass(frozen=True)
class RefinementReport:
    """Summary statistics from partition-refinement convergence."""

    coverage_molecules: int
    atom_templates: int
    initial_classes: int
    final_classes: int
    iterations: int
    bond_types: int
    angle_types: int
    proper_quartets: int
    proper_lines: int
    improper_types: int
    max_proper_terms: int


@dataclass(frozen=True)
class RosemaryTypedLibrary:
    """Complete deterministically typed parameter tables for protein + POPC residues."""

    atom_types: tuple[AtomTypeDefinition, ...]
    residue_atom_types: dict[str, tuple[str, ...]]
    residue_impropers: dict[str, tuple[tuple[str, str, str, str], ...]]
    bonds: tuple[tuple[str, str, float, float], ...]
    angles: tuple[tuple[str, str, str, float, float], ...]
    torsions: tuple[tuple[str, str, str, str, tuple[ProperTermSpec, ...]], ...]
    impropers: tuple[tuple[str, str, str, str, float, float], ...]
    report: RefinementReport


def encode_rosemary_type_name(
    index: int,
    *,
    width: int = 3,
    reserved: frozenset[str] = RESERVED_OPC3_TYPE_NAMES,
) -> str:
    """Encode non-negative ``index`` as uppercase ``R`` + base36 (``<= 8`` chars).

    Defaults to fixed 3-digit base36 (e.g. ``R000``..``RZZZ``, 4 chars total) so
    names sort identically numerically and lexicographically and cannot collide with
    3-letter ``RUB``. Raises if ``reserved`` is hit or length exceeds 8 characters.
    """
    if index < 0:
        raise ValueError(f"Type index must be >= 0, got {index}")
    digits: list[str] = []
    n = index
    while n > 0:
        digits.append(_BASE36[n % 36])
        n //= 36
    encoded = ("".join(reversed(digits)) or "0").rjust(width, "0")
    name = f"R{encoded}"
    if not TYPE_NAME_REGEX.match(name):
        raise ValueError(f"Generated type name {name!r} violates Q uppercase <=8-char rule")
    if name in reserved:
        raise ValueError(f"Generated type name {name!r} collides with reserved OPC3 type")
    return name


def refine_atom_types(
    atom_templates: Sequence[Hashable],
    initial_classes: dict[Hashable, Hashable],
    bond_occurrences: Iterable[tuple[tuple[Hashable, Hashable], Hashable]],
    angle_occurrences: Iterable[tuple[tuple[Hashable, Hashable, Hashable], Hashable]],
    proper_occurrences: Iterable[tuple[tuple[Hashable, Hashable, Hashable, Hashable], Hashable]],
    improper_occurrences: Iterable[tuple[tuple[Hashable, Hashable, Hashable, Hashable], Hashable]],
    *,
    max_iterations: int = 100,
) -> tuple[dict[Hashable, int], int]:
    """Iteratively split atom equivalence classes until Q parameter lookups are unambiguous.

    Every bond/angle/proper type tuple (forward or reverse) and every unordered
    improper type multiset maps to at most one parameter at convergence.
    """
    ordered_templates = sorted(atom_templates, key=repr)
    bonds = sorted(set(bond_occurrences), key=lambda item: (repr(item[0]), repr(item[1])))
    angles = sorted(set(angle_occurrences), key=lambda item: (repr(item[0]), repr(item[1])))
    propers = sorted(set(proper_occurrences), key=lambda item: (repr(item[0]), repr(item[1])))
    impropers = sorted(set(improper_occurrences), key=lambda item: (repr(item[0]), repr(item[1])))

    unique_init = sorted({initial_classes[a] for a in ordered_templates}, key=repr)
    init_rank = {sig: idx for idx, sig in enumerate(unique_init)}
    cls: dict[Hashable, int] = {a: init_rank[initial_classes[a]] for a in ordered_templates}

    for iteration in range(max_iterations):
        b_map: dict[tuple[int, int], set[Hashable]] = defaultdict(set)
        for (a0, a1), prm in bonds:
            c0, c1 = cls[a0], cls[a1]
            b_map[(c0, c1) if c0 <= c1 else (c1, c0)].add(prm)
        b_conf = {k for k, vals in b_map.items() if len(vals) > 1}

        a_map: dict[tuple[int, int, int], set[Hashable]] = defaultdict(set)
        for (a0, a1, a2), prm in angles:
            c = (cls[a0], cls[a1], cls[a2])
            a_map[c if c <= c[::-1] else c[::-1]].add(prm)
        a_conf = {k for k, vals in a_map.items() if len(vals) > 1}

        p_map: dict[tuple[int, int, int, int], set[Hashable]] = defaultdict(set)
        for (a0, a1, a2, a3), prm in propers:
            c = (cls[a0], cls[a1], cls[a2], cls[a3])
            p_map[c if c <= c[::-1] else c[::-1]].add(prm)
        p_conf = {k for k, vals in p_map.items() if len(vals) > 1}

        i_map: dict[tuple[int, int, int, int], set[Hashable]] = defaultdict(set)
        for (a0, a1, a2, a3), prm in impropers:
            i_map[tuple(sorted((cls[a0], cls[a1], cls[a2], cls[a3])))].add(prm)  # type: ignore[arg-type]
        i_conf = {k for k, vals in i_map.items() if len(vals) > 1}

        if not (b_conf or a_conf or p_conf or i_conf):
            return cls, iteration

        refine_sigs: dict[Hashable, set[tuple[Any, ...]]] = defaultdict(set)
        for (a0, a1), prm in bonds:
            c0, c1 = cls[a0], cls[a1]
            key = (c0, c1) if c0 <= c1 else (c1, c0)
            if key in b_conf:
                refine_sigs[a0].add(("B", 0, c1, prm))
                refine_sigs[a1].add(("B", 0, c0, prm))

        for (a0, a1, a2), prm in angles:
            c = (cls[a0], cls[a1], cls[a2])
            key = c if c <= c[::-1] else c[::-1]
            if key in a_conf:
                refine_sigs[a0].add(("A", 0, (c[1], c[2]), prm))
                refine_sigs[a1].add(("A", 1, (min(c[0], c[2]), max(c[0], c[2])), prm))
                refine_sigs[a2].add(("A", 0, (c[1], c[0]), prm))

        for (a0, a1, a2, a3), prm in propers:
            c = (cls[a0], cls[a1], cls[a2], cls[a3])
            key = c if c <= c[::-1] else c[::-1]
            if key in p_conf:
                refine_sigs[a0].add(("P", 0, (c[1], c[2], c[3]), prm))
                refine_sigs[a1].add(("P", 1, (c[0], c[2], c[3]), prm))
                refine_sigs[a2].add(("P", 1, (c[3], c[1], c[0]), prm))
                refine_sigs[a3].add(("P", 0, (c[2], c[1], c[0]), prm))

        for (a0, a1, a2, a3), prm in impropers:
            cs = (cls[a0], cls[a1], cls[a2], cls[a3])
            key = tuple(sorted(cs))
            if key in i_conf:
                for pos, ax in enumerate((a0, a1, a2, a3)):
                    others = tuple(sorted(cs[j] for j in range(4) if j != pos))
                    refine_sigs[ax].add(("I", others, prm))

        next_sigs: dict[Hashable, tuple[Any, ...]] = {
            a: (cls[a], tuple(sorted(refine_sigs[a], key=repr))) for a in ordered_templates
        }
        if len(set(next_sigs.values())) == len(set(cls.values())):
            # Break symmetric deadlocks on conflicting atoms only.
            for a in refine_sigs:
                next_sigs[a] = (cls[a], repr(a))

        uniq = sorted(set(next_sigs.values()), key=repr)
        rank = {sig: idx for idx, sig in enumerate(uniq)}
        cls = {a: rank[next_sigs[a]] for a in ordered_templates}

    raise RuntimeError(f"Partition refinement did not converge within {max_iterations} iterations")


def _with_disulfide_partner(
    seq: tuple[str, ...],
) -> tuple[tuple[str, ...], tuple[tuple[tuple[int, str], tuple[int, str]], ...]]:
    """Pair any unpaired ``CYX``/``NCYX``/``CCYX`` with an ``ACE-CYX-NME`` disulfide partner."""
    cyx_idxs = [i for i, r in enumerate(seq) if r in ("CYX", "NCYX", "CCYX")]
    if not cyx_idxs:
        return seq, ()
    if len(cyx_idxs) == 2:
        return seq, (((cyx_idxs[0], "SG"), (cyx_idxs[1], "SG")),)
    if len(cyx_idxs) == 1:
        partner_idx = len(seq) + 1
        return seq + ("ACE", "CYX", "NME"), (((cyx_idxs[0], "SG"), (partner_idx, "SG")),)
    raise ValueError(f"Unexpected CYX count in sequence {seq!r}")


def build_rosemary_coverage_set(
    definitions: dict[str, ResidueDefinition],
) -> tuple[list[tuple[tuple[str, ...], tuple[tuple[tuple[int, str], tuple[int, str]], ...], str | None]], ...]:
    """Build deterministic coverage molecules for protein + POPC partition refinement.

    Returns ``(primary_specs, nhe_specs)`` where ``nhe_specs`` isolates ``NHE``-touching
    terms so ``NHE`` primary-amide termini do not create unresolvable peptide-backbone
    SMIRKS conflicts on ``{ALA}``..``{SEP}``.
    """
    middles = sorted(k for k, d in definitions.items() if d.kind == "middle")
    nterms = sorted(k for k, d in definitions.items() if d.kind == "n_term")
    cterms = sorted(k for k, d in definitions.items() if d.kind == "c_term")

    primary: list[tuple[tuple[str, ...], tuple[tuple[tuple[int, str], tuple[int, str]], ...], str | None]] = []
    for x in middles:
        for y in middles:
            seq, dis = _with_disulfide_partner(("ACE", x, y, "NME"))
            primary.append((seq, dis, None))
    for nx in nterms:
        seq, dis = _with_disulfide_partner((nx, "NME"))
        primary.append((seq, dis, None))
        for y in middles:
            seq, dis = _with_disulfide_partner((nx, y, "NME"))
            primary.append((seq, dis, None))
    for x in middles:
        for cy in cterms:
            seq, dis = _with_disulfide_partner(("ACE", x, cy))
            primary.append((seq, dis, None))
    for cy in cterms:
        seq, dis = _with_disulfide_partner(("ACE", cy))
        primary.append((seq, dis, None))
    primary.append((("ACE", "NME"), (), None))
    for nx in nterms:
        for cy in cterms:
            seq, dis = _with_disulfide_partner((nx, cy))
            primary.append((seq, dis, None))

    # Additional disulfide-bridge combinations across terminal cystines.
    for dseq in (
        ("NCYX", "NME", "NCYX", "NME"),
        ("ACE", "CCYX", "ACE", "CCYX"),
        ("NCYX", "NME", "ACE", "CCYX"),
    ):
        seq, dis = _with_disulfide_partner(dseq)
        primary.append((seq, dis, None))

    if "POP" in definitions:
        primary.append((("POP",), (), None))

    nhe_specs: list[tuple[tuple[str, ...], tuple[tuple[tuple[int, str], tuple[int, str]], ...], str | None]] = []
    if "NHE" in definitions:
        for x in middles:
            seq, dis = _with_disulfide_partner(("ACE", x, "NHE"))
            nhe_specs.append((seq, dis, "NHE"))
        for nx in nterms:
            seq, dis = _with_disulfide_partner((nx, "NHE"))
            nhe_specs.append((seq, dis, "NHE"))
        nhe_specs.append((("ACE", "NHE"), (), "NHE"))

    return primary, nhe_specs


def _make_typing_forcefield(offxml: str) -> object:
    """Clone ``ForceField(offxml)`` with dummy zero charges so typing skips NAGL inference."""
    from openff.toolkit import ForceField
    from openff.units import unit

    ff = ForceField(offxml)
    if "NAGLCharges" in ff.registered_parameter_handlers:
        ff.deregister_parameter_handler("NAGLCharges")
    lc = ff.get_parameter_handler("LibraryCharges")
    lc.add_parameter({"smirks": "[*:1]", "charge1": 0.0 * unit.elementary_charge, "id": "zero_dummy"})
    return ff


def _extract_residue_impropers(
    definitions: dict[str, ResidueDefinition],
    ff_typing: object,
) -> dict[str, tuple[tuple[str, str, str, str], ...]]:
    """Extract OpenMM-ordered trefoil ``[impropers]`` per residue template from Interchange."""
    from openff.interchange import Interchange
    from openff.toolkit import Topology
    from openff.units import unit

    impropers_by_res: dict[str, tuple[tuple[str, str, str, str], ...]] = {}
    for resname, defn in definitions.items():
        frag_seq, target_idx, disulf, _ = _fragment_spec_for_residue(defn)
        mol, amap = build_openff_molecule_from_residues(
            frag_seq, definitions, disulfide_pairs=disulf
        )
        rev_idx = {idx: (ri, aname) for (ri, aname), idx in amap.items()}
        ic = Interchange.from_smirnoff(
            ff_typing, Topology.from_molecules([mol]), allow_nonintegral_charges=True
        )
        imp_col = ic["ImproperTorsions"]

        entries: list[tuple[str, str, str, str]] = []
        for top_key, pot_key in imp_col.key_map.items():
            q = tuple(int(x) for x in top_key.atom_indices)
            pot = imp_col.potentials[pot_key]
            periodicity = int(round(float(pot.parameters["periodicity"].m_as(unit.dimensionless))))
            if periodicity != 2:
                raise ValueError(f"Residue {resname!r} improper has periodicity={periodicity} != 2")
            c_ri, c_name = rev_idx[q[0]]
            if c_ri != target_idx:
                continue

            mapped: list[str] = [c_name]
            for idx in q[1:]:
                n_ri, n_name = rev_idx[idx]
                if n_ri == target_idx:
                    mapped.append(n_name)
                elif n_ri == target_idx - 1 and n_name == "C":
                    mapped.append("-C")
                elif n_ri == target_idx + 1 and n_name == "N":
                    mapped.append("+N")
                else:
                    raise ValueError(
                        f"Residue {resname!r} improper {q} crosses unexpected boundary "
                        f"{(n_ri, n_name)} from target_idx={target_idx}"
                    )
            entries.append(tuple(mapped))  # type: ignore[arg-type]

        if len(entries) % 3 != 0:
            raise RuntimeError(
                f"Residue {resname!r} has {len(entries)} improper lines (expected multiple of 3)"
            )
        impropers_by_res[resname] = tuple(entries)
    return impropers_by_res


def generate_rosemary_typed_library(
    definitions: dict[str, ResidueDefinition],
    *,
    offxml: str = DEFAULT_ROSEMARY_OFFXML,
    vdw_scale_14: float = 0.5,
) -> RosemaryTypedLibrary:
    """Run coverage labeling + partition refinement to generate deterministic Q protein/POPC types."""
    from openff.interchange import Interchange
    from openff.toolkit import Topology
    from openff.units import unit

    ff_typing = _make_typing_forcefield(offxml)
    primary_specs, nhe_specs = build_rosemary_coverage_set(definitions)
    all_specs = list(primary_specs) + list(nhe_specs)

    atom_vdw_sigs: dict[tuple[str, str], set[tuple[str, str, float, float, float]]] = defaultdict(set)
    atom_masses: dict[tuple[str, str], set[float]] = defaultdict(set)
    bond_occ: list[tuple[tuple[tuple[str, str], tuple[str, str]], tuple[float, float]]] = []
    angle_occ: list[
        tuple[tuple[tuple[str, str], tuple[str, str], tuple[str, str]], tuple[float, float]]
    ] = []
    proper_occ: list[
        tuple[
            tuple[tuple[str, str], tuple[str, str], tuple[str, str], tuple[str, str]],
            tuple[ProperTermSpec, ...],
        ]
    ] = []
    improper_occ: list[
        tuple[
            tuple[tuple[str, str], tuple[str, str], tuple[str, str], tuple[str, str]],
            tuple[float, float],
        ]
    ] = []

    rmin_half_factor = (2.0 ** (1.0 / 6.0)) / 2.0
    mass_cache: dict[int, float] = {}
    max_proper_terms = 0

    for seq, disulf, only_res in all_specs:
        mol, amap = build_openff_molecule_from_residues(seq, definitions, disulfide_pairs=disulf)
        rev_map = {idx: (seq[ri], aname) for (ri, aname), idx in amap.items()}
        ic = Interchange.from_smirnoff(
            ff_typing, Topology.from_molecules([mol]), allow_nonintegral_charges=True
        )

        # Extract standard atomic masses from OpenMM export once per atomic number.
        if any(atom.atomic_number not in mass_cache for atom in mol.atoms):
            import openmm

            omm_sys = ic.to_openmm(combine_nonbonded_forces=False)
            for idx, atom in enumerate(mol.atoms):
                if atom.atomic_number not in mass_cache:
                    mass_cache[atom.atomic_number] = float(
                        omm_sys.getParticleMass(idx).value_in_unit(openmm.unit.dalton)
                    )

        vdw_col = ic["vdW"]
        for top_key, pot_key in vdw_col.key_map.items():
            idx = top_key.atom_indices[0]
            tmpl = rev_map[idx]
            if only_res is not None and tmpl[0] != only_res:
                continue
            pot = vdw_col.potentials[pot_key]
            sigma = float(pot.parameters["sigma"].m_as(unit.angstrom))
            eps = float(pot.parameters["epsilon"].m_as(unit.kilocalorie_per_mole))
            rmin_half = sigma * rmin_half_factor
            mass = mass_cache[mol.atoms[idx].atomic_number]
            atom_masses[tmpl].add(round(mass, 6))
            atom_vdw_sigs[tmpl].add(
                (mol.atoms[idx].symbol, str(pot_key.id), round(rmin_half, 10), round(eps, 12), round(mass, 6))
            )

        b_col = ic["Bonds"]
        for top_key, pot_key in b_col.key_map.items():
            i0, i1 = top_key.atom_indices
            tup = (rev_map[i0], rev_map[i1])
            if only_res is not None and not any(t[0] == only_res for t in tup):
                continue
            pot = b_col.potentials[pot_key]
            prm = (
                round(float(pot.parameters["k"].m_as(unit.kilocalorie_per_mole / unit.angstrom ** 2)), 8),
                round(float(pot.parameters["length"].m_as(unit.angstrom)), 8),
            )
            bond_occ.append((tup, prm))

        a_col = ic["Angles"]
        for top_key, pot_key in a_col.key_map.items():
            i0, i1, i2 = top_key.atom_indices
            tup = (rev_map[i0], rev_map[i1], rev_map[i2])
            if only_res is not None and not any(t[0] == only_res for t in tup):
                continue
            pot = a_col.potentials[pot_key]
            prm = (
                round(float(pot.parameters["k"].m_as(unit.kilocalorie_per_mole / unit.radian ** 2)), 8),
                round(float(pot.parameters["angle"].m_as(unit.degree)), 8),
            )
            angle_occ.append((tup, prm))

        p_col = ic["ProperTorsions"]
        by_quartet: dict[tuple[int, int, int, int], list[ProperTermSpec]] = defaultdict(list)
        for top_key, pot_key in p_col.key_map.items():
            q = tuple(int(x) for x in top_key.atom_indices)
            pot = p_col.potentials[pot_key]
            by_quartet[q].append(
                ProperTermSpec(
                    k=round(float(pot.parameters["k"].m_as(unit.kilocalorie_per_mole)), 10),
                    periodicity=int(round(float(pot.parameters["periodicity"].m_as(unit.dimensionless)))),
                    phase=round(float(pot.parameters["phase"].m_as(unit.degree)), 6),
                    idivf=round(float(pot.parameters["idivf"].m_as(unit.dimensionless)), 6),
                )
            )
        for q, terms in by_quartet.items():
            tup = tuple(rev_map[i] for i in q)
            if only_res is not None and not any(t[0] == only_res for t in tup):
                continue
            if len(terms) > Q_MAX_TOR_TERMS:
                raise RuntimeError(
                    f"Proper torsion {tup} has {len(terms)} terms, exceeding qprep torcode%cod({Q_MAX_TOR_TERMS})"
                )
            max_proper_terms = max(max_proper_terms, len(terms))
            canon_terms = tuple(sorted(terms, key=lambda t: (t.periodicity, t.phase, t.k, t.idivf)))
            proper_occ.append((tup, canon_terms))  # type: ignore[arg-type]

        i_col = ic["ImproperTorsions"]
        for top_key, pot_key in i_col.key_map.items():
            q = tuple(int(x) for x in top_key.atom_indices)
            tup = tuple(rev_map[i] for i in q)
            if only_res is not None and not any(t[0] == only_res for t in tup):
                continue
            pot = i_col.potentials[pot_key]
            periodicity = int(round(float(pot.parameters["periodicity"].m_as(unit.dimensionless))))
            if periodicity != 2:
                raise ValueError(f"Improper {tup} has periodicity={periodicity}, expected 2")
            k_raw = float(pot.parameters["k"].m_as(unit.kilocalorie_per_mole))
            idivf = float(pot.parameters["idivf"].m_as(unit.dimensionless))
            phase = float(pot.parameters["phase"].m_as(unit.degree))
            prm = (round(k_raw / idivf, 10), round(phase % 360.0, 6))
            improper_occ.append((tup, prm))  # type: ignore[arg-type]

    all_templates = [
        (resname, aname) for resname in definitions for aname in definitions[resname].atom_names
    ]
    missing = [t for t in all_templates if t not in atom_vdw_sigs]
    if missing:
        raise RuntimeError(f"Uncovered atom templates in coverage set: {missing[:10]}")
    multi_vdw = {t: sigs for t, sigs in atom_vdw_sigs.items() if len(sigs) != 1}
    if multi_vdw:
        raise RuntimeError(f"Templates with non-unique vdW parameters: {list(multi_vdw.items())[:5]}")

    init_classes = {t: next(iter(atom_vdw_sigs[t])) for t in all_templates}
    cls_by_template, iterations = refine_atom_types(
        all_templates,
        init_classes,
        bond_occ,
        angle_occ,
        proper_occ,
        improper_occ,
    )

    # Order classes deterministically by initial (element, vdW SMIRKS id) then first (resname, aname).
    templates_by_cls: dict[int, list[tuple[str, str]]] = defaultdict(list)
    for t in all_templates:
        templates_by_cls[cls_by_template[t]].append(t)
    res_order = {resname: idx for idx, resname in enumerate(definitions)}
    atom_order = {
        (resname, aname): idx
        for resname, defn in definitions.items()
        for idx, aname in enumerate(defn.atom_names)
    }

    sorted_cls_ids = sorted(
        templates_by_cls.keys(),
        key=lambda cid: (
            init_classes[templates_by_cls[cid][0]],
            min((res_order[t[0]], atom_order[t]) for t in templates_by_cls[cid]),
        ),
    )

    if len(sorted_cls_ids) > Q_MAX_SHRT:
        raise RuntimeError(
            f"Generated {len(sorted_cls_ids)} atom types exceeding Q MAX_SHRT ({Q_MAX_SHRT})"
        )

    type_name_by_cls = {cid: encode_rosemary_type_name(idx) for idx, cid in enumerate(sorted_cls_ids)}
    type_by_template = {t: type_name_by_cls[cls_by_template[t]] for t in all_templates}

    atom_types: list[AtomTypeDefinition] = []
    for cid in sorted_cls_ids:
        tname = type_name_by_cls[cid]
        elem, vdw_id, rmin_half, eps, mass = init_classes[templates_by_cls[cid][0]]
        atom_types.append(
            AtomTypeDefinition(
                name=tname,
                element=elem,
                vdw_smirks_id=vdw_id,
                rmin_half=rmin_half,
                eps=eps,
                eps14=eps * vdw_scale_14,
                mass=mass,
            )
        )

    residue_atom_types = {
        resname: tuple(type_by_template[(resname, aname)] for aname in defn.atom_names)
        for resname, defn in definitions.items()
    }

    # Build deduplicated, deterministically sorted parameter tables and verify uniqueness.
    bond_table: dict[tuple[str, str], tuple[float, float]] = {}
    for (a0, a1), prm in bond_occ:
        t0, t1 = type_by_template[a0], type_by_template[a1]
        key = (t0, t1) if t0 <= t1 else (t1, t0)
        if key in bond_table and bond_table[key] != prm:
            raise AssertionError(f"Unresolved bond conflict on {key}: {bond_table[key]} vs {prm}")
        bond_table[key] = prm

    angle_table: dict[tuple[str, str, str], tuple[float, float]] = {}
    for (a0, a1, a2), prm in angle_occ:
        tup = (type_by_template[a0], type_by_template[a1], type_by_template[a2])
        key = tup if tup <= tup[::-1] else tup[::-1]
        if key in angle_table and angle_table[key] != prm:
            raise AssertionError(f"Unresolved angle conflict on {key}: {angle_table[key]} vs {prm}")
        angle_table[key] = prm

    proper_table: dict[tuple[str, str, str, str], tuple[ProperTermSpec, ...]] = {}
    for (a0, a1, a2, a3), prm in proper_occ:
        tup = (
            type_by_template[a0],
            type_by_template[a1],
            type_by_template[a2],
            type_by_template[a3],
        )
        key = tup if tup <= tup[::-1] else tup[::-1]
        if key in proper_table and proper_table[key] != prm:
            raise AssertionError(f"Unresolved proper conflict on {key}: {proper_table[key]} vs {prm}")
        proper_table[key] = prm

    improper_table: dict[tuple[str, str, str, str], tuple[tuple[str, str, str, str], float, float]] = {}
    for (a0, a1, a2, a3), prm in improper_occ:
        ordered = (
            type_by_template[a0],
            type_by_template[a1],
            type_by_template[a2],
            type_by_template[a3],
        )
        ukey: tuple[str, str, str, str] = tuple(sorted(ordered))  # type: ignore[assignment]
        if ukey in improper_table:
            prev_k, prev_phase = improper_table[ukey][1], improper_table[ukey][2]
            if (prev_k, prev_phase) != prm:
                raise AssertionError(
                    f"Unresolved improper conflict on {ukey}: {(prev_k, prev_phase)} vs {prm}"
                )
        else:
            improper_table[ukey] = (ordered, prm[0], prm[1])

    residue_impropers = _extract_residue_impropers(definitions, ff_typing)

    bonds_sorted = tuple((k[0], k[1], v[0], v[1]) for k, v in sorted(bond_table.items()))
    angles_sorted = tuple((k[0], k[1], k[2], v[0], v[1]) for k, v in sorted(angle_table.items()))
    torsions_sorted = tuple((k[0], k[1], k[2], k[3], v) for k, v in sorted(proper_table.items()))
    impropers_sorted = tuple(
        (v[0][0], v[0][1], v[0][2], v[0][3], v[1], v[2])
        for _, v in sorted(improper_table.items())
    )
    proper_lines = sum(len(t[4]) for t in torsions_sorted)

    report = RefinementReport(
        coverage_molecules=len(all_specs),
        atom_templates=len(all_templates),
        initial_classes=len(set(init_classes.values())),
        final_classes=len(atom_types),
        iterations=iterations,
        bond_types=len(bonds_sorted),
        angle_types=len(angles_sorted),
        proper_quartets=len(torsions_sorted),
        proper_lines=proper_lines,
        improper_types=len(impropers_sorted),
        max_proper_terms=max_proper_terms,
    )

    return RosemaryTypedLibrary(
        atom_types=tuple(atom_types),
        residue_atom_types=residue_atom_types,
        residue_impropers=residue_impropers,
        bonds=bonds_sorted,
        angles=angles_sorted,
        torsions=torsions_sorted,
        impropers=impropers_sorted,
        report=report,
    )
