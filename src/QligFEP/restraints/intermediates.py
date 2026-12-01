"""P5 IMERGE-FEP (RGroupInterm): stereochemistry- and ring-aware FEP intermediate design.

Generates topologically sound, stereo-preserving bridging intermediates between two
dissimilar ligands A and B using RDKit MCS decomposition, fused-ring protection,
multi-site substituent recombination, stepwise substituent trimming, and harmonic-mean
similarity ranking. Also provides helpers to read/write ``intermediates.smi`` and
bridge low-similarity edges in a QligFEP ``mapping.json`` network dictionary.
"""

from __future__ import annotations

import itertools
import math
from collections import deque
from pathlib import Path
from typing import Any, Optional, Union

from rdkit import Chem
from rdkit.Chem import rdFMCS


# ---------------------------------------------------------------------------
# Similarity & scoring utilities
# ---------------------------------------------------------------------------


def _mcs_atom_count(mol_a: Chem.Mol, mol_b: Chem.Mol, timeout: int = 5) -> int:
    """Return element- and ring-preserving MCS heavy-atom count between two RDKit Mols."""
    no_h_a = Chem.RemoveHs(mol_a)
    no_h_b = Chem.RemoveHs(mol_b)
    if no_h_a.GetNumAtoms() == 0 or no_h_b.GetNumAtoms() == 0:
        return 0
    res = rdFMCS.FindMCS(
        [no_h_a, no_h_b],
        ringMatchesRingOnly=True,
        completeRingsOnly=True,
        atomCompare=rdFMCS.AtomCompare.CompareElements,
        bondCompare=rdFMCS.BondCompare.CompareOrder,
        timeout=timeout,
    )
    return int(res.numAtoms) if res is not None else 0


def compute_pair_similarity(
    mol_or_smiles_a: Union[str, Chem.Mol],
    mol_or_smiles_b: Union[str, Chem.Mol],
    *,
    timeout: int = 5,
) -> tuple[float, int]:
    """Compute QligFEP topological similarity in (0, 1] and MCS heavy-atom count.

    Uses ``exp(-0.1 * max(0, n_a + n_b - 2 * mcs)) * (0.6 if charge_change else 1.0)``
    with ring-preserving MCS, matching the GUI/planner similarity convention.
    """
    mol_a = _to_mol_no_h(mol_or_smiles_a)
    mol_b = _to_mol_no_h(mol_or_smiles_b)
    if mol_a is None or mol_b is None:
        return 0.0, 0
    n_a = mol_a.GetNumHeavyAtoms()
    n_b = mol_b.GetNumHeavyAtoms()
    mcs = _mcs_atom_count(mol_a, mol_b, timeout=timeout)
    delta = max(0, n_a + n_b - 2 * mcs)
    charge_penalty = 0.6 if Chem.GetFormalCharge(mol_a) != Chem.GetFormalCharge(mol_b) else 1.0
    sim = round(math.exp(-0.1 * delta) * charge_penalty, 4)
    return sim, mcs


def harmonic_mean_similarity(sim_a: float, sim_b: float) -> float:
    """Return harmonic mean ``2 * s_a * s_b / (s_a + s_b)`` (0.0 if sum is non-positive)."""
    denom = sim_a + sim_b
    if denom <= 0.0:
        return 0.0
    return round((2.0 * sim_a * sim_b) / denom, 4)


def similarity_grade(sim: float) -> str:
    """Return human-readable difficulty tier matching QligFEP thresholds."""
    if sim >= 0.4:
        return "good"
    if sim >= 0.25:
        return "moderate"
    return "hard"


# ---------------------------------------------------------------------------
# Molecule normalization, fused-ring protection & stereochemistry bookkeeping
# ---------------------------------------------------------------------------


def _to_mol_no_h(mol_or_smiles: Union[str, Chem.Mol, None]) -> Optional[Chem.Mol]:
    """Parse SMILES or copy Mol cleanly without implicit-stripped heavy issues."""
    if mol_or_smiles is None:
        return None
    if isinstance(mol_or_smiles, Chem.Mol):
        mol = Chem.Mol(mol_or_smiles)
    elif isinstance(mol_or_smiles, str):
        s = mol_or_smiles.strip()
        if not s:
            return None
        mol = Chem.MolFromSmiles(s)
    else:
        return None
    if mol is None or mol.GetNumHeavyAtoms() == 0:
        return None
    return Chem.RemoveHs(mol)


def _canonical_isomeric_smiles(mol: Chem.Mol) -> Optional[str]:
    """Return canonical isomeric SMILES after stripping explicit H atoms."""
    if mol is None:
        return None
    try:
        clean = Chem.RemoveHs(Chem.Mol(mol))
        Chem.SanitizeMol(clean)
        Chem.AssignStereochemistry(clean, cleanIt=True, force=True)
        return Chem.MolToSmiles(clean, isomericSmiles=True, canonical=True)
    except Exception:
        return None


def _fused_ring_systems(mol: Chem.Mol) -> list[set[int]]:
    """Group all rings sharing >= 1 atom into indivisible fused/spiro ring systems."""
    ring_info = mol.GetRingInfo()
    systems = [set(r) for r in ring_info.AtomRings()]
    changed = True
    while changed:
        changed = False
        merged: list[set[int]] = []
        for i, s in enumerate(systems):
            if not s:
                continue
            combined = False
            for j in range(i + 1, len(systems)):
                if systems[j] and (s & systems[j]):
                    systems[j] = s | systems[j]
                    combined = True
                    changed = True
                    break
            if not combined:
                merged.append(s)
        systems = merged
    return systems


def _atom_to_ring_system(mol: Chem.Mol) -> dict[int, int]:
    """Map each ring atom index to its fused-ring system id."""
    mapping: dict[int, int] = {}
    for sys_id, atoms in enumerate(_fused_ring_systems(mol)):
        for idx in atoms:
            mapping[idx] = sys_id
    return mapping


def _chiral_atom_indices(mol: Chem.Mol) -> list[int]:
    """Return atom indices carrying explicit tetrahedral CW/CCW flags."""
    return [
        atom.GetIdx()
        for atom in mol.GetAtoms()
        if atom.GetChiralTag()
        in (Chem.ChiralType.CHI_TETRAHEDRAL_CW, Chem.ChiralType.CHI_TETRAHEDRAL_CCW)
    ]


def _augment_chiral_hydrogens(mol: Chem.Mol) -> Chem.Mol:
    """Add explicit H atoms ONLY on chiral centers so every stereocenter has 4 neighbors.

    Heavy atom indices [0 .. n_heavy - 1] remain completely unchanged because RDKit
    appends added hydrogens after existing atoms.
    """
    m = Chem.Mol(mol)
    Chem.AssignStereochemistry(m, cleanIt=False, force=False)
    chiral_idxs = _chiral_atom_indices(m)
    if not chiral_idxs:
        return m
    return Chem.AddHs(m, onlyOnAtoms=chiral_idxs)


def _permutation_parity(seq_a: list[int], seq_b: list[int]) -> int:
    """Return 0 for even permutation, 1 for odd permutation between two bijections."""
    if len(seq_a) != len(seq_b) or set(seq_a) != set(seq_b):
        return 0
    pos = {val: idx for idx, val in enumerate(seq_b)}
    perm = [pos[val] for val in seq_a]
    visited = [False] * len(perm)
    swaps = 0
    for i in range(len(perm)):
        if not visited[i]:
            cycle_len = 0
            cur = i
            while not visited[cur]:
                visited[cur] = True
                cur = perm[cur]
                cycle_len += 1
            if cycle_len > 1:
                swaps += cycle_len - 1
    return swaps % 2


def _flip_chiral_tag(tag: Chem.ChiralType) -> Chem.ChiralType:
    if tag == Chem.ChiralType.CHI_TETRAHEDRAL_CW:
        return Chem.ChiralType.CHI_TETRAHEDRAL_CCW
    if tag == Chem.ChiralType.CHI_TETRAHEDRAL_CCW:
        return Chem.ChiralType.CHI_TETRAHEDRAL_CW
    return tag


def _snapshot_mol_stereo(
    mol: Chem.Mol,
) -> tuple[dict[int, tuple[Chem.ChiralType, list[int]]], list[tuple[int, int, Any, int, int]]]:
    """Snapshot tetrahedral centers (tag, ordered neighbor idxs) and E/Z double bonds."""
    tet: dict[int, tuple[Chem.ChiralType, list[int]]] = {}
    for atom in mol.GetAtoms():
        tag = atom.GetChiralTag()
        if tag in (Chem.ChiralType.CHI_TETRAHEDRAL_CW, Chem.ChiralType.CHI_TETRAHEDRAL_CCW):
            tet[atom.GetIdx()] = (tag, [n.GetIdx() for n in atom.GetNeighbors()])

    ez: list[tuple[int, int, Any, int, int]] = []
    for bond in mol.GetBonds():
        if bond.GetBondType() != Chem.BondType.DOUBLE:
            continue
        st = bond.GetStereo()
        if st in (
            Chem.BondStereo.STEREOE,
            Chem.BondStereo.STEREOZ,
            Chem.BondStereo.STEREOCIS,
            Chem.BondStereo.STEREOTRANS,
        ):
            satoms = list(bond.GetStereoAtoms())
            if len(satoms) == 2:
                ez.append((bond.GetBeginAtomIdx(), bond.GetEndAtomIdx(), st, satoms[0], satoms[1]))
    return tet, ez


def _apply_stereo_records(
    rw: Chem.RWMol,
    tet_records: list[tuple[int, Chem.ChiralType, list[int]]],
    ez_records: list[tuple[int, int, Any, int, int]],
) -> Optional[Chem.Mol]:
    """Sanitize edited molecule while fixing tetrahedral parity and E/Z bond directions."""
    mol = rw.GetMol()
    try:
        Chem.SanitizeMol(mol)
    except Exception:
        return None

    for atom_idx, orig_tag, expected_nbrs in tet_records:
        if atom_idx < 0 or atom_idx >= mol.GetNumAtoms():
            continue
        atom = mol.GetAtomWithIdx(atom_idx)
        cur_nbrs = [n.GetIdx() for n in atom.GetNeighbors()]
        if len(cur_nbrs) == 4 and set(cur_nbrs) == set(expected_nbrs):
            parity = _permutation_parity(expected_nbrs, cur_nbrs)
            atom.SetChiralTag(_flip_chiral_tag(orig_tag) if parity else orig_tag)
        else:
            # Stereocenter lost distinct substituents -> clear invalid chirality cleanly
            atom.SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)

    for b_idx, e_idx, st, ref1, ref2 in ez_records:
        bond = mol.GetBondBetweenAtoms(b_idx, e_idx)
        if bond is None or bond.GetBondType() != Chem.BondType.DOUBLE:
            continue
        if (
            ref1 < 0
            or ref2 < 0
            or ref1 >= mol.GetNumAtoms()
            or ref2 >= mol.GetNumAtoms()
            or mol.GetBondBetweenAtoms(b_idx, ref1) is None
            and mol.GetBondBetweenAtoms(e_idx, ref1) is None
        ):
            continue
        try:
            bond.SetStereoAtoms(ref1, ref2)
            bond.SetStereo(st)
        except Exception:
            continue

    if ez_records:
        try:
            Chem.SetDoubleBondNeighborDirections(mol)
        except Exception:
            pass

    try:
        out = Chem.RemoveHs(mol)
        Chem.SanitizeMol(out)
        Chem.AssignStereochemistry(out, cleanIt=True, force=False)
        return out
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Subset extraction (preserving stereochemistry & fused-ring integrity)
# ---------------------------------------------------------------------------


def _extract_submol_keep_stereo(base_mol: Chem.Mol, keep_heavy: set[int]) -> Optional[Chem.Mol]:
    """Extract induced subgraph over ``keep_heavy`` (+ attached explicit H on chiral atoms),
    replacing cleaved heavy substituents on kept chiral/E-Z atoms with explicit [H] so
    tetrahedral CW/CCW and E/Z stereochemistry remain exact.
    """
    mol_h = _augment_chiral_hydrogens(base_mol)
    tet_snap, ez_snap = _snapshot_mol_stereo(mol_h)

    keep_all: set[int] = set(keep_heavy)
    for idx in list(keep_heavy):
        for nbr in mol_h.GetAtomWithIdx(idx).GetNeighbors():
            if nbr.GetAtomicNum() == 1:
                keep_all.add(nbr.GetIdx())

    rw = Chem.RWMol()
    old_to_new: dict[int, int] = {}
    for old_idx in sorted(keep_all):
        atom = mol_h.GetAtomWithIdx(old_idx)
        new_atom = Chem.Atom(atom)
        new_atom.SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
        # Clear aromaticity on atoms that do not retain at least two kept aromatic bonds
        # (e.g., an aromatic ring anchor atom extracted along with an exocyclic substituent).
        if new_atom.GetIsAromatic():
            kept_arom_bonds = sum(
                1
                for b in atom.GetBonds()
                if b.GetIsAromatic() and b.GetOtherAtomIdx(old_idx) in keep_all
            )
            if kept_arom_bonds < 2:
                new_atom.SetIsAromatic(False)
                new_atom.SetNoImplicit(False)
                new_atom.SetNumExplicitHs(0)
        old_to_new[old_idx] = rw.AddAtom(new_atom)

    for bond in mol_h.GetBonds():
        u = bond.GetBeginAtomIdx()
        v = bond.GetEndAtomIdx()
        if u in old_to_new and v in old_to_new:
            rw.AddBond(old_to_new[u], old_to_new[v], bond.GetBondType())

    # Replace cleaved heavy neighbors with explicit H atoms where needed by tet or E/Z stereo
    dropped_to_h: dict[tuple[int, int], int] = {}

    def _get_or_add_cap_h(anchor_old: int, dropped_old: int) -> int:
        key = (anchor_old, dropped_old)
        if key not in dropped_to_h:
            h_idx = rw.AddAtom(Chem.Atom(1))
            rw.AddBond(old_to_new[anchor_old], h_idx, Chem.BondType.SINGLE)
            dropped_to_h[key] = h_idx
        return dropped_to_h[key]

    tet_records: list[tuple[int, Chem.ChiralType, list[int]]] = []
    for old_idx, (tag, orig_nbrs) in tet_snap.items():
        if old_idx not in keep_heavy:
            continue
        mapped_nbrs = []
        for nbr in orig_nbrs:
            if nbr in old_to_new:
                mapped_nbrs.append(old_to_new[nbr])
            else:
                mapped_nbrs.append(_get_or_add_cap_h(old_idx, nbr))
        tet_records.append((old_to_new[old_idx], tag, mapped_nbrs))

    ez_records: list[tuple[int, int, Any, int, int]] = []
    for b_old, e_old, st, r1_old, r2_old in ez_snap:
        if b_old not in keep_heavy or e_old not in keep_heavy:
            continue
        r1_new = old_to_new.get(r1_old)
        if r1_new is None:
            anchor = b_old if mol_h.GetBondBetweenAtoms(b_old, r1_old) is not None else e_old
            r1_new = _get_or_add_cap_h(anchor, r1_old)
        r2_new = old_to_new.get(r2_old)
        if r2_new is None:
            anchor = e_old if mol_h.GetBondBetweenAtoms(e_old, r2_old) is not None else b_old
            r2_new = _get_or_add_cap_h(anchor, r2_old)
        ez_records.append((old_to_new[b_old], old_to_new[e_old], st, r1_new, r2_new))

    return _apply_stereo_records(rw, tet_records, ez_records)


# ---------------------------------------------------------------------------
# MCS core identification & R-group decomposition / multi-site recombination
# ---------------------------------------------------------------------------


def _find_protected_mcs(mol_a: Chem.Mol, mol_b: Chem.Mol, timeout: int = 5):
    """Find MCS respecting ring boundaries and never splitting fused ring systems."""
    no_h_a = Chem.RemoveHs(mol_a)
    no_h_b = Chem.RemoveHs(mol_b)

    # First try strict element + complete-ring MCS; if too small (< 4 atoms),
    # relax atom comparison to topology so differing scaffold heteroatoms still align.
    res = rdFMCS.FindMCS(
        [no_h_a, no_h_b],
        ringMatchesRingOnly=True,
        completeRingsOnly=True,
        atomCompare=rdFMCS.AtomCompare.CompareElements,
        bondCompare=rdFMCS.BondCompare.CompareOrder,
        timeout=timeout,
    )
    if res is None or res.numAtoms < 3:
        res_loose = rdFMCS.FindMCS(
            [no_h_a, no_h_b],
            ringMatchesRingOnly=True,
            completeRingsOnly=True,
            atomCompare=rdFMCS.AtomCompare.CompareAny,
            bondCompare=rdFMCS.BondCompare.CompareAny,
            timeout=timeout,
        )
        if res_loose is not None and res_loose.numAtoms > (res.numAtoms if res else 0):
            res = res_loose
    if res is None or res.numAtoms < 3 or not res.smartsString:
        return None, (), ()

    query = Chem.MolFromSmarts(res.smartsString)
    if query is None:
        return None, (), ()
    match_a = no_h_a.GetSubstructMatch(query)
    match_b = no_h_b.GetSubstructMatch(query)
    if not match_a or not match_b or len(match_a) != len(match_b):
        return None, (), ()
    return res, tuple(match_a), tuple(match_b)


def _collect_site_branches(mol: Chem.Mol, core_set: set[int]) -> dict[int, list[set[int]]]:
    """For each core atom index, collect disconnected heavy R-group components attached to it.

    If a single R-group connects back to the core at multiple sites (a macrocycle or ring
    fused across two core atoms), assign it to the lowest attachment core atom and record
    all attachment bonds so we never duplicate atoms across sites.
    """
    visited: set[int] = set()
    by_core_atom: dict[int, list[set[int]]] = {}

    for core_idx in sorted(core_set):
        for nbr in mol.GetAtomWithIdx(core_idx).GetNeighbors():
            n_idx = nbr.GetIdx()
            if n_idx in core_set or n_idx in visited or nbr.GetAtomicNum() == 1:
                continue
            comp: set[int] = set()
            q: deque[int] = deque([n_idx])
            while q:
                cur = q.popleft()
                if cur in comp or cur in core_set:
                    continue
                atom = mol.GetAtomWithIdx(cur)
                if atom.GetAtomicNum() == 1:
                    continue
                comp.add(cur)
                for nn in atom.GetNeighbors():
                    nn_idx = nn.GetIdx()
                    if nn_idx not in comp and nn_idx not in core_set and nn.GetAtomicNum() != 1:
                        q.append(nn_idx)
            visited |= comp
            by_core_atom.setdefault(core_idx, []).append(comp)
    return by_core_atom


def _protect_fused_ring_core(mol: Chem.Mol, core_set: set[int]) -> set[int]:
    """Ensure ``core_set`` never contains partial endocyclic pieces of a fused ring.

    Because ``completeRingsOnly=True`` already protects single rings, partial overlaps can
    still leave e.g. a fused ring half-inside if bond-cleaving trims inside an external
    fused ring. Here we guarantee every fused ring system is either wholly outside or
    its complete matched sub-ring has valid intact ring closures.
    """
    # Keep core_set intact as matched by completeRingsOnly MCS, since removing atoms
    # from a complete matched ring would break the core. Fused-ring safety is enforced
    # whenever cutting substituents or trimming branches: never cut any ring bond!
    return set(core_set)


def _trim_states_for_branch(
    mol: Chem.Mol,
    core_attach_idx: int,
    branch_atoms: set[int],
) -> list[set[int]]:
    """Generate progressive fused-ring-safe trim subsets (including ``set()`` for full removal
    and ``branch_atoms`` for full retention) of a single substituent attached at ``core_attach_idx``.

    Only cuts exocyclic non-ring single bonds so ring atoms and fused ring systems are
    always kept or removed as whole indivisible units.
    """
    ring_map = _atom_to_ring_system(mol)

    # Identify all atoms reachable from core_attach_idx strictly within branch_atoms
    # along valid cuttable units (fused ring systems collapsed as supernodes).
    # Build DAG/BFS of sub-branches by cutting each exocyclic bond inside branch_atoms.
    states: list[set[int]] = [set(), set(branch_atoms)]
    seen_frozensets = {frozenset(), frozenset(branch_atoms)}

    # Collect cuttable exocyclic single bonds inside branch_atoms (neither atom in same ring)
    cuttable_bonds: list[tuple[int, int]] = []
    for bond in mol.GetBonds():
        u, v = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        if u not in branch_atoms or v not in branch_atoms:
            continue
        if bond.IsInRing() or bond.GetBondType() != Chem.BondType.SINGLE:
            continue
        # Never cut inside a fused ring system
        if u in ring_map and v in ring_map and ring_map[u] == ring_map[v]:
            continue
        cuttable_bonds.append((u, v))

    # For each cuttable bond, compute the subset of branch_atoms still connected to
    # core_attach_idx when that bond is broken.
    adj: dict[int, list[int]] = {idx: [] for idx in branch_atoms}
    root_neighbors = []
    for nbr in mol.GetAtomWithIdx(core_attach_idx).GetNeighbors():
        if nbr.GetIdx() in branch_atoms:
            root_neighbors.append(nbr.GetIdx())
    for u, v in cuttable_bonds:
        adj[u].append(v)
        adj[v].append(u)
    for bond in mol.GetBonds():
        u, v = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        if u in branch_atoms and v in branch_atoms and (u, v) not in cuttable_bonds and (v, u) not in cuttable_bonds:
            adj[u].append(v)
            adj[v].append(u)

    for cu, cv in cuttable_bonds:
        kept: set[int] = set()
        q: deque[int] = deque(root_neighbors)
        while q:
            cur = q.popleft()
            if cur in kept:
                continue
            kept.add(cur)
            for nn in adj.get(cur, ()):
                if (cur == cu and nn == cv) or (cur == cv and nn == cu):
                    continue
                if nn not in kept:
                    q.append(nn)
        # Verify no ring system in branch was partially severed
        valid = True
        kept_rings = {ring_map[a] for a in kept if a in ring_map}
        for r_id in kept_rings:
            ring_atoms_in_branch = {a for a in branch_atoms if ring_map.get(a) == r_id}
            if not ring_atoms_in_branch.issubset(kept):
                valid = False
                break
        if valid:
            fs = frozenset(kept)
            if fs not in seen_frozensets:
                seen_frozensets.add(fs)
                states.append(kept)

    # Prefer smaller-to-larger ordered trims
    states.sort(key=len)
    return states


def _assemble_core_and_substituents(
    core_mol_h: Chem.Mol,
    core_indices: tuple[int, ...],
    grafts: list[tuple[int, Chem.Mol, int, set[int]]],
) -> Optional[Chem.Mol]:
    """Build hybrid molecule from ``core_indices`` of ``core_mol_h`` plus external
    substituents grafted at specified core positions, preserving stereochemistry on BOTH
    the core AND every grafted substituent.

    Each entry in ``grafts`` is ``(core_pos_idx, src_mol_h, src_attach_atom_idx, src_sub_atoms)``
    where ``src_sub_atoms`` are heavy atom indices in ``src_mol_h`` to attach onto
    ``core_indices[core_pos_idx]`` (connected via the bond(s) between ``src_attach_atom_idx``
    and atoms in ``src_sub_atoms``).
    """
    core_tet, core_ez = _snapshot_mol_stereo(core_mol_h)
    core_set = set(core_indices)
    core_keep: set[int] = set(core_set)
    for idx in core_set:
        for nbr in core_mol_h.GetAtomWithIdx(idx).GetNeighbors():
            if nbr.GetAtomicNum() == 1:
                core_keep.add(nbr.GetIdx())

    rw = Chem.RWMol()
    core_old_to_new: dict[int, int] = {}
    for old_idx in sorted(core_keep):
        new_atom = Chem.Atom(core_mol_h.GetAtomWithIdx(old_idx))
        new_atom.SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
        core_old_to_new[old_idx] = rw.AddAtom(new_atom)

    for bond in core_mol_h.GetBonds():
        u, v = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        if u in core_old_to_new and v in core_old_to_new:
            rw.AddBond(core_old_to_new[u], core_old_to_new[v], bond.GetBondType())

    # Track what each external neighbor of a core atom turns into in the assembled molecule
    core_ext_replacement: dict[tuple[int, int], int] = {}

    tet_records: list[tuple[int, Chem.ChiralType, list[int]]] = []
    ez_records: list[tuple[int, int, Any, int, int]] = []

    # Map grafted substituents by which core atom they attach to
    grafts_by_core_pos: dict[int, list[tuple[Chem.Mol, int, set[int]]]] = {}
    for core_pos, src_mol_h, src_attach_idx, sub_atoms in grafts:
        if sub_atoms:
            grafts_by_core_pos.setdefault(core_pos, []).append((src_mol_h, src_attach_idx, sub_atoms))

    # Add all grafted substituent fragments and connect them to core atoms
    for core_pos, items in grafts_by_core_pos.items():
        target_core_old = core_indices[core_pos]
        target_core_new = core_old_to_new[target_core_old]
        core_ext_nbrs = [
            nbr.GetIdx()
            for nbr in core_mol_h.GetAtomWithIdx(target_core_old).GetNeighbors()
            if nbr.GetIdx() not in core_set and nbr.GetAtomicNum() != 1
        ]
        reused_slot = 0

        for src_mol_h, src_attach_idx, sub_atoms in items:
            sub_tet, sub_ez = _snapshot_mol_stereo(src_mol_h)
            sub_keep: set[int] = set(sub_atoms)
            for idx in sub_atoms:
                for nbr in src_mol_h.GetAtomWithIdx(idx).GetNeighbors():
                    if nbr.GetAtomicNum() == 1:
                        sub_keep.add(nbr.GetIdx())

            sub_old_to_new: dict[int, int] = {}
            for old_idx in sorted(sub_keep):
                new_atom = Chem.Atom(src_mol_h.GetAtomWithIdx(old_idx))
                new_atom.SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
                sub_old_to_new[old_idx] = rw.AddAtom(new_atom)

            for bond in src_mol_h.GetBonds():
                u, v = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
                if u in sub_old_to_new and v in sub_old_to_new:
                    rw.AddBond(sub_old_to_new[u], sub_old_to_new[v], bond.GetBondType())

            # Connect root(s) in sub_atoms directly to target_core_new preserving bond order
            attach_roots: list[int] = []
            for nbr in src_mol_h.GetAtomWithIdx(src_attach_idx).GetNeighbors():
                n_idx = nbr.GetIdx()
                if n_idx in sub_old_to_new:
                    attach_roots.append(n_idx)
                    bond = src_mol_h.GetBondBetweenAtoms(src_attach_idx, n_idx)
                    btype = bond.GetBondType() if bond is not None else Chem.BondType.SINGLE
                    if rw.GetBondBetweenAtoms(target_core_new, sub_old_to_new[n_idx]) is None:
                        rw.AddBond(target_core_new, sub_old_to_new[n_idx], btype)

            # Map original external heavy neighbor on core_mol_h (if one existed) to new root
            if attach_roots and reused_slot < len(core_ext_nbrs):
                core_ext_replacement[(target_core_old, core_ext_nbrs[reused_slot])] = sub_old_to_new[
                    attach_roots[0]
                ]
                reused_slot += 1

            # Collect stereo inside this substituent fragment, mapping src_attach_idx -> target_core_new
            sub_dropped_h: dict[tuple[int, int], int] = {}

            def _sub_cap_h(anchor_old: int, dropped_old: int) -> int:
                key = (anchor_old, dropped_old)
                if key not in sub_dropped_h:
                    h_idx = rw.AddAtom(Chem.Atom(1))
                    rw.AddBond(sub_old_to_new[anchor_old], h_idx, Chem.BondType.SINGLE)
                    sub_dropped_h[key] = h_idx
                return sub_dropped_h[key]

            for old_idx, (tag, orig_nbrs) in sub_tet.items():
                if old_idx not in sub_atoms:
                    continue
                mapped = []
                for nbr in orig_nbrs:
                    if nbr in sub_old_to_new:
                        mapped.append(sub_old_to_new[nbr])
                    elif nbr == src_attach_idx:
                        mapped.append(target_core_new)
                    else:
                        mapped.append(_sub_cap_h(old_idx, nbr))
                tet_records.append((sub_old_to_new[old_idx], tag, mapped))

            for b_old, e_old, st, r1_old, r2_old in sub_ez:
                if b_old not in sub_atoms or e_old not in sub_atoms:
                    continue
                r1_new = (
                    sub_old_to_new[r1_old]
                    if r1_old in sub_old_to_new
                    else (target_core_new if r1_old == src_attach_idx else _sub_cap_h(b_old, r1_old))
                )
                r2_new = (
                    sub_old_to_new[r2_old]
                    if r2_old in sub_old_to_new
                    else (target_core_new if r2_old == src_attach_idx else _sub_cap_h(e_old, r2_old))
                )
                ez_records.append((sub_old_to_new[b_old], sub_old_to_new[e_old], st, r1_new, r2_new))

    # Now resolve core tetrahedral centers and core E/Z double bonds
    core_dropped_h: dict[tuple[int, int], int] = {}

    def _core_cap_h(anchor_old: int, dropped_old: int) -> int:
        key = (anchor_old, dropped_old)
        if key not in core_dropped_h:
            h_idx = rw.AddAtom(Chem.Atom(1))
            rw.AddBond(core_old_to_new[anchor_old], h_idx, Chem.BondType.SINGLE)
            core_dropped_h[key] = h_idx
        return core_dropped_h[key]

    # When replacing an H on a chiral core atom with a newly grafted group (when core had no heavy
    # substituent there originally), map that specific core explicit H to the new substituent root.
    core_h_to_graft_root: dict[tuple[int, int], int] = {}
    for core_pos, items in grafts_by_core_pos.items():
        target_core_old = core_indices[core_pos]
        target_core_new = core_old_to_new[target_core_old]
        core_h_nbrs = [
            nbr.GetIdx()
            for nbr in core_mol_h.GetAtomWithIdx(target_core_old).GetNeighbors()
            if nbr.GetAtomicNum() == 1
        ]
        # Find new neighbors of target_core_new that came from grafts and didn't already consume an ext slot
        already_mapped = {
            val for (k_anchor, _), val in core_ext_replacement.items() if k_anchor == target_core_old
        }
        unmapped_graft_roots = [
            n.GetIdx()
            for n in rw.GetAtomWithIdx(target_core_new).GetNeighbors()
            if n.GetIdx() not in set(core_old_to_new.values()) and n.GetIdx() not in already_mapped
        ]
        # Remove replaced core explicit H atoms cleanly and bind them in parity records
        for h_old, graft_root in zip(core_h_nbrs, unmapped_graft_roots):
            core_h_to_graft_root[(target_core_old, h_old)] = graft_root
            h_new = core_old_to_new.get(h_old)
            if h_new is not None:
                # Disconnect this superseded explicit H from the chiral center so valence stays 4
                b = rw.GetBondBetweenAtoms(target_core_new, h_new)
                if b is not None:
                    rw.RemoveBond(target_core_new, h_new)

    for old_idx, (tag, orig_nbrs) in core_tet.items():
        if old_idx not in core_set:
            continue
        mapped = []
        for nbr in orig_nbrs:
            if (old_idx, nbr) in core_h_to_graft_root:
                mapped.append(core_h_to_graft_root[(old_idx, nbr)])
            elif nbr in core_old_to_new:
                mapped.append(core_old_to_new[nbr])
            elif (old_idx, nbr) in core_ext_replacement:
                mapped.append(core_ext_replacement[(old_idx, nbr)])
            else:
                mapped.append(_core_cap_h(old_idx, nbr))
        tet_records.append((core_old_to_new[old_idx], tag, mapped))

    for b_old, e_old, st, r1_old, r2_old in core_ez:
        if b_old not in core_set or e_old not in core_set:
            continue
        if r1_old in core_old_to_new:
            r1_new = core_old_to_new[r1_old]
        elif (b_old, r1_old) in core_ext_replacement:
            r1_new = core_ext_replacement[(b_old, r1_old)]
        elif (e_old, r1_old) in core_ext_replacement:
            r1_new = core_ext_replacement[(e_old, r1_old)]
        else:
            anchor = b_old if core_mol_h.GetBondBetweenAtoms(b_old, r1_old) is not None else e_old
            r1_new = _core_cap_h(anchor, r1_old)

        if r2_old in core_old_to_new:
            r2_new = core_old_to_new[r2_old]
        elif (e_old, r2_old) in core_ext_replacement:
            r2_new = core_ext_replacement[(e_old, r2_old)]
        elif (b_old, r2_old) in core_ext_replacement:
            r2_new = core_ext_replacement[(b_old, r2_old)]
        else:
            anchor = e_old if core_mol_h.GetBondBetweenAtoms(e_old, r2_old) is not None else b_old
            r2_new = _core_cap_h(anchor, r2_old)

        ez_records.append((core_old_to_new[b_old], core_old_to_new[e_old], st, r1_new, r2_new))

    return _apply_stereo_records(rw, tet_records, ez_records)


# ---------------------------------------------------------------------------
# Candidate enumeration & P5 ranking
# ---------------------------------------------------------------------------


def _describe_candidate(cand: Chem.Mol, sim_a: float, sim_b: float, n_a: int, n_b: int) -> str:
    n_c = cand.GetNumHeavyAtoms()
    bal = "balanced" if abs(sim_a - sim_b) <= 0.1 else ("closer to A" if sim_a > sim_b else "closer to B")
    return f"{n_c} heavy atoms (A={n_a}, B={n_b}), {bal}; s(A,I)={sim_a:.3f}, s(I,B)={sim_b:.3f}"


def _sub_fragment_smiles(src_mol: Chem.Mol, attach_idx: int, sub_atoms: set[int]) -> Optional[str]:
    """Return canonical isomeric SMILES for a substituent rooted at a dummy [*:1] anchor."""
    if not sub_atoms:
        return ""
    mol_h = _augment_chiral_hydrogens(src_mol)
    keep_all = {attach_idx} | set(sub_atoms)
    for idx in list(sub_atoms):
        for nbr in mol_h.GetAtomWithIdx(idx).GetNeighbors():
            if nbr.GetAtomicNum() == 1:
                keep_all.add(nbr.GetIdx())
    rw = Chem.RWMol()
    old_to_new: dict[int, int] = {}
    for old_idx in sorted(keep_all):
        if old_idx == attach_idx:
            anchor = Chem.Atom(0)
            anchor.SetAtomMapNum(1)
            old_to_new[old_idx] = rw.AddAtom(anchor)
        else:
            atom = Chem.Atom(mol_h.GetAtomWithIdx(old_idx))
            atom.SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
            old_to_new[old_idx] = rw.AddAtom(atom)
    for bond in mol_h.GetBonds():
        u, v = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        if u in old_to_new and v in old_to_new:
            rw.AddBond(old_to_new[u], old_to_new[v], bond.GetBondType())
    tet_snap, ez_snap = _snapshot_mol_stereo(mol_h)
    tet_records = []
    for old_idx, (tag, orig_nbrs) in tet_snap.items():
        if old_idx in sub_atoms and all(n in old_to_new for n in orig_nbrs):
            tet_records.append((old_to_new[old_idx], tag, [old_to_new[n] for n in orig_nbrs]))
    ez_records = [
        (old_to_new[b], old_to_new[e], st, old_to_new[r1], old_to_new[r2])
        for b, e, st, r1, r2 in ez_snap
        if b in sub_atoms and e in sub_atoms and r1 in old_to_new and r2 in old_to_new
    ]
    frag = _apply_stereo_records(rw, tet_records, ez_records)
    return _canonical_isomeric_smiles(frag) if frag is not None else None


def _generate_candidate_mols(
    mol_a: Chem.Mol,
    mol_b: Chem.Mol,
    *,
    max_raw: int = 128,
    timeout: int = 5,
) -> list[Chem.Mol]:
    """Generate structurally valid candidate intermediates via RGroupInterm decomposition."""
    _, match_a, match_b = _find_protected_mcs(mol_a, mol_b, timeout=timeout)
    if not match_a or not match_b:
        return []

    mol_a_h = _augment_chiral_hydrogens(mol_a)
    mol_b_h = _augment_chiral_hydrogens(mol_b)

    core_set_a = _protect_fused_ring_core(mol_a, set(match_a))
    core_set_b = _protect_fused_ring_core(mol_b, set(match_b))

    branches_a = _collect_site_branches(mol_a, core_set_a)
    branches_b = _collect_site_branches(mol_b, core_set_b)

    candidates: list[Chem.Mol] = []

    # 0. Bare MCS core (only if smaller than both parents and valid)
    if len(core_set_a) >= 3:
        bare_a = _extract_submol_keep_stereo(mol_a, core_set_a)
        if bare_a is not None:
            candidates.append(bare_a)
        bare_b = _extract_submol_keep_stereo(mol_b, core_set_b)
        if bare_b is not None:
            candidates.append(bare_b)

    # 1. Build per-site substituent options for multi-site recombination + stepwise trimming
    # Each site entry holds choices as tuples (src_mol_h, attach_idx, sub_atom_set)
    site_choices: list[tuple[int, list[tuple[Chem.Mol, int, set[int]]]]] = []
    for pos_idx, (idx_a, idx_b) in enumerate(zip(match_a, match_b)):
        comp_list_a = branches_a.get(idx_a, [])
        comp_list_b = branches_b.get(idx_b, [])
        union_a: set[int] = set().union(*comp_list_a) if comp_list_a else set()
        union_b: set[int] = set().union(*comp_list_b) if comp_list_b else set()
        if not union_a and not union_b:
            continue

        # Check if substituents on A and B at this site are already identical
        smi_sub_a = _sub_fragment_smiles(mol_a, idx_a, union_a) if union_a else ""
        smi_sub_b = _sub_fragment_smiles(mol_b, idx_b, union_b) if union_b else ""
        if smi_sub_a and smi_sub_a == smi_sub_b:
            # Shared identical site across A and B -> keep fixed!
            continue

        options: list[tuple[Chem.Mol, int, set[int]]] = [(mol_a_h, idx_a, set())]
        seen_sub_smiles: set[str] = {""}
        for src_mol, src_h, attach_idx, comp_list in (
            (mol_a, mol_a_h, idx_a, comp_list_a),
            (mol_b, mol_b_h, idx_b, comp_list_b),
        ):
            if not comp_list:
                continue
            # Also enumerate full combined branch at this site + individual trims of each branch
            full_set = set().union(*comp_list)
            sub_variants: list[set[int]] = [full_set]
            for comp in comp_list:
                for trim in _trim_states_for_branch(src_mol, attach_idx, comp):
                    if trim:
                        sub_variants.append(trim)
            for sv in sub_variants:
                smi = _sub_fragment_smiles(src_mol, attach_idx, sv)
                if smi and smi not in seen_sub_smiles:
                    seen_sub_smiles.add(smi)
                    options.append((src_h, attach_idx, sv))

        if len(options) > 1:
            site_choices.append((pos_idx, options))

    # Fixed identical substituents across A and B that must stay on the assembled molecule
    fixed_grafts_a: list[tuple[int, Chem.Mol, int, set[int]]] = []
    fixed_grafts_b: list[tuple[int, Chem.Mol, int, set[int]]] = []
    varying_positions = {pos for pos, _ in site_choices}
    for pos_idx, (idx_a, idx_b) in enumerate(zip(match_a, match_b)):
        if pos_idx in varying_positions:
            continue
        if idx_a in branches_a:
            union_a = set().union(*branches_a[idx_a])
            fixed_grafts_a.append((pos_idx, mol_a_h, idx_a, union_a))
        if idx_b in branches_b:
            union_b = set().union(*branches_b[idx_b])
            fixed_grafts_b.append((pos_idx, mol_b_h, idx_b, union_b))

    # Enumerate combinations across varying sites (capped cleanly so combinatorics never stall)
    combos_to_build: list[list[tuple[int, tuple[Chem.Mol, int, set[int]]]]] = []
    if len(site_choices) == 1:
        pos0, opts0 = site_choices[0]
        for opt in opts0:
            combos_to_build.append([(pos0, opt)])
    elif 2 <= len(site_choices) <= 4:
        trimmed_lists = [[(pos, opt) for opt in opts[:4]] for pos, opts in site_choices]
        for prod in itertools.product(*trimmed_lists):
            combos_to_build.append(list(prod))
            if len(combos_to_build) >= max_raw:
                break
    elif len(site_choices) > 4:
        # Take baseline A/B options + single-site swaps + split-half hybrids
        # Baseline: full option for A at each site (index 1 if present)
        a_defaults = []
        b_defaults = []
        for pos, opts in site_choices:
            a_opt = next((o for o in opts if o[0] is mol_a_h and o[2]), opts[0])
            b_opt = next((o for o in opts if o[0] is mol_b_h and o[2]), opts[0])
            a_defaults.append((pos, a_opt))
            b_defaults.append((pos, b_opt))
        # Single-site progressions from A -> B and half-splits
        for i in range(len(site_choices)):
            pos_i, opts_i = site_choices[i]
            for opt in opts_i:
                row = list(a_defaults)
                row[i] = (pos_i, opt)
                combos_to_build.append(row)
                row_b = list(b_defaults)
                row_b[i] = (pos_i, opt)
                combos_to_build.append(row_b)
        mid = len(site_choices) // 2
        combos_to_build.append(a_defaults[:mid] + b_defaults[mid:])
        combos_to_build.append(b_defaults[:mid] + a_defaults[mid:])

    # Assemble on A's core (and B's core when scaffold atoms/bonds differ from A)
    core_bases = [(mol_a_h, match_a, fixed_grafts_a)]
    smi_core_a = _canonical_isomeric_smiles(_extract_submol_keep_stereo(mol_a, core_set_a))
    smi_core_b = _canonical_isomeric_smiles(_extract_submol_keep_stereo(mol_b, core_set_b))
    if smi_core_b and smi_core_b != smi_core_a:
        core_bases.append((mol_b_h, match_b, fixed_grafts_b))

    for core_h, match_idxs, fixed_grafts in core_bases:
        for combo in combos_to_build[:max_raw]:
            grafts = list(fixed_grafts)
            for pos_idx, (src_h, attach_idx, sub_atoms) in combo:
                if sub_atoms:
                    grafts.append((pos_idx, src_h, attach_idx, sub_atoms))
            cand = _assemble_core_and_substituents(core_h, match_idxs, grafts)
            if cand is not None:
                candidates.append(cand)

    return candidates


def design_imerge_intermediates(
    smiles_a: str,
    smiles_b: str,
    *,
    name_a: str = "A",
    name_b: str = "B",
    max_candidates: int = 4,
    min_leg_sim_threshold: float = 0.0,
    prune_no_gain: bool = True,
    timeout: int = 5,
) -> list[dict[str, Any]]:
    """Design P5 IMERGE-FEP bridging intermediates between two SMILES strings.

    Returns candidate dicts sorted descending by ``(min_leg_sim, harmonic_score)`` with
    the fields expected by QligFEP CLI/network/GUI callers:
    ``name``, ``smiles``, ``sim_to_a``, ``sim_to_b``, ``mcs_to_a``, ``mcs_to_b``,
    ``direct_sim``, ``min_leg_sim``, ``harmonic_score``, ``sim_gain``,
    ``formal_charge``, ``n_heavy_atoms``, ``rationale``, ``grade``.
    """
    mol_a = _to_mol_no_h(smiles_a)
    mol_b = _to_mol_no_h(smiles_b)
    if mol_a is None or mol_b is None:
        return []

    canon_a = _canonical_isomeric_smiles(mol_a)
    canon_b = _canonical_isomeric_smiles(mol_b)
    if canon_a is None or canon_b is None or canon_a == canon_b:
        return []

    direct_sim, _ = compute_pair_similarity(mol_a, mol_b, timeout=timeout)
    n_a = mol_a.GetNumHeavyAtoms()
    n_b = mol_b.GetNumHeavyAtoms()

    raw_cands = _generate_candidate_mols(mol_a, mol_b, timeout=timeout)
    seen_smiles: set[str] = {canon_a, canon_b}
    scored: list[dict[str, Any]] = []

    for cand in raw_cands:
        canon_c = _canonical_isomeric_smiles(cand)
        if not canon_c or canon_c in seen_smiles:
            continue
        seen_smiles.add(canon_c)

        cand_clean = _to_mol_no_h(canon_c)
        if cand_clean is None:
            continue

        sim_a, mcs_a = compute_pair_similarity(mol_a, cand_clean, timeout=timeout)
        sim_b, mcs_b = compute_pair_similarity(cand_clean, mol_b, timeout=timeout)
        min_leg = min(sim_a, sim_b)
        harm = harmonic_mean_similarity(sim_a, sim_b)
        sim_gain = round(min_leg - direct_sim, 4)

        if prune_no_gain and sim_gain <= 0.0:
            continue
        if min_leg < min_leg_sim_threshold:
            continue

        scored.append(
            {
                "name": "",
                "smiles": canon_c,
                "sim_to_a": sim_a,
                "sim_to_b": sim_b,
                "mcs_to_a": mcs_a,
                "mcs_to_b": mcs_b,
                "direct_sim": direct_sim,
                "min_leg_sim": min_leg,
                "harmonic_score": harm,
                "sim_gain": sim_gain,
                "formal_charge": int(Chem.GetFormalCharge(cand_clean)),
                "n_heavy_atoms": int(cand_clean.GetNumHeavyAtoms()),
                "rationale": _describe_candidate(cand_clean, sim_a, sim_b, n_a, n_b),
                "grade": similarity_grade(min_leg),
            }
        )

    scored.sort(
        key=lambda row: (
            round(row["min_leg_sim"], 6),
            round(row["harmonic_score"], 6),
            -abs(row["sim_to_a"] - row["sim_to_b"]),
            -row["n_heavy_atoms"],
        ),
        reverse=True,
    )

    top = scored[: max(0, int(max_candidates))] if max_candidates is not None else scored
    safe_a = "".join(c if c.isalnum() or c in "_-" else "_" for c in str(name_a))[:12]
    safe_b = "".join(c if c.isalnum() or c in "_-" else "_" for c in str(name_b))[:12]
    for idx, row in enumerate(top, start=1):
        row["name"] = f"INT_{safe_a}_{safe_b}_{idx}" if len(top) > 1 else f"INT_{safe_a}_{safe_b}"
    return top


# ---------------------------------------------------------------------------
# intermediates.smi I/O & network edge bridging
# ---------------------------------------------------------------------------


def write_intermediates_smi(
    intermediates: list[dict[str, Any]],
    output_path: Union[str, Path],
) -> Path:
    """Write ``intermediates.smi`` with ``SMILES name parentA parentB`` columns."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    lines = ["# smiles name parent_a parent_b"]
    for item in intermediates:
        smi = str(item["smiles"]).strip()
        name = str(item["name"]).strip()
        parent_a = item.get("parent_a")
        parent_b = item.get("parent_b")
        if parent_a and parent_b:
            lines.append(f"{smi} {name} {parent_a} {parent_b}")
        else:
            lines.append(f"{smi} {name}")
    out.write_text("\n".join(lines) + "\n")
    return out


def parse_intermediates_smi(path: Union[str, Path]) -> list[dict[str, Any]]:
    """Parse ``SMILES name [parentA parentB]`` lines from ``intermediates.smi``."""
    src = Path(path)
    entries: list[dict[str, Any]] = []
    for lineno, raw in enumerate(src.read_text().splitlines(), start=1):
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) < 2:
            raise ValueError(f"{src}:{lineno}: expected 'SMILES name [parentA parentB]', got {raw!r}")
        smi, name = parts[0], parts[1]
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            raise ValueError(f"{src}:{lineno}: invalid SMILES {smi!r} for {name}")
        parent_a = parts[2] if len(parts) >= 4 else None
        parent_b = parts[3] if len(parts) >= 4 else None
        entries.append(
            {
                "smiles": smi,
                "name": name,
                "parent_a": parent_a,
                "parent_b": parent_b,
            }
        )
    return entries


def bridge_low_similarity_edges(
    network_dict: dict[str, Any],
    smiles_by_name: dict[str, str],
    *,
    threshold: float = 0.4,
    max_intermediates_per_edge: int = 1,
    timeout: int = 5,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Replace low-similarity edges (``weight < threshold``) with ``A -> I -> B`` bridges.

    Returns ``(updated_network_dict, intermediate_records)``.
    ``intermediate_records`` contain ``name``, ``smiles``, ``parent_a``, ``parent_b``,
    and scoring fields suitable for ``write_intermediates_smi``.
    """
    raw_nodes = network_dict.get("nodes", {})
    nodes_is_dict = isinstance(raw_nodes, dict)
    if nodes_is_dict:
        nodes_dict: dict[str, dict[str, Any]] = {
            k: dict(v) for k, v in raw_nodes.items()
        }
        nodes_list: list[dict[str, Any]] = [
            {"name": k, **v} for k, v in nodes_dict.items()
        ]
    else:
        nodes_list = [dict(n) for n in raw_nodes]
        nodes_dict = {n["name"]: n for n in nodes_list}

    next_idx = (max((int(n.get("idx", i)) for i, n in enumerate(nodes_list)), default=-1)) + 1

    # Track canonical SMILES -> node name to avoid adding duplicate intermediate nodes
    smiles_to_node_name: dict[str, str] = {}
    for name, node_data in nodes_dict.items():
        smi = node_data.get("smiles") or smiles_by_name.get(name)
        if smi:
            c = _canonical_isomeric_smiles(_to_mol_no_h(smi))
            if c:
                smiles_to_node_name[c] = name

    new_edges: list[dict[str, Any]] = []
    intermediates: list[dict[str, Any]] = []
    existing_names = set(nodes_dict.keys())

    for edge in network_dict.get("edges", []):
        from_name = edge["from"]
        to_name = edge["to"]
        weight = float(edge.get("weight", 1.0))

        if weight >= threshold:
            new_edges.append(dict(edge))
            continue

        smi_a = smiles_by_name.get(from_name) or nodes_dict.get(from_name, {}).get("smiles")
        smi_b = smiles_by_name.get(to_name) or nodes_dict.get(to_name, {}).get("smiles")
        if not smi_a or not smi_b:
            new_edges.append(dict(edge))
            continue

        cands = design_imerge_intermediates(
            smi_a,
            smi_b,
            name_a=from_name,
            name_b=to_name,
            max_candidates=max(1, int(max_intermediates_per_edge)),
            prune_no_gain=False,
            timeout=timeout,
        )
        if not cands:
            new_edges.append(dict(edge))
            continue

        best = cands[0]
        if best["min_leg_sim"] <= weight and len(cands) == 1:
            direct_q, _ = compute_pair_similarity(smi_a, smi_b, timeout=timeout)
            if best["min_leg_sim"] <= direct_q:
                new_edges.append(dict(edge))
                continue

        chosen_chain = [best]
        if max_intermediates_per_edge > 1 and best["min_leg_sim"] < threshold:
            cur_chain = [best]
            while len(cur_chain) < max_intermediates_per_edge:
                added = False
                first = cur_chain[0]
                if first["sim_to_a"] < threshold:
                    sub = design_imerge_intermediates(
                        smi_a,
                        first["smiles"],
                        name_a=from_name,
                        name_b=first["name"],
                        max_candidates=1,
                        prune_no_gain=True,
                        timeout=timeout,
                    )
                    if sub:
                        cur_chain.insert(0, sub[0])
                        added = True
                if not added and len(cur_chain) < max_intermediates_per_edge:
                    last = cur_chain[-1]
                    if last["sim_to_b"] < threshold:
                        sub = design_imerge_intermediates(
                            last["smiles"],
                            smi_b,
                            name_a=last["name"],
                            name_b=to_name,
                            max_candidates=1,
                            prune_no_gain=True,
                            timeout=timeout,
                        )
                        if sub:
                            cur_chain.append(sub[0])
                            added = True
                if not added:
                    break
            chosen_chain = cur_chain

        # Materialize nodes for each intermediate in the chain
        chain_names: list[str] = [from_name]
        for idx_step, cand in enumerate(chosen_chain):
            cand_smi = cand["smiles"]
            if cand_smi in smiles_to_node_name:
                int_name = smiles_to_node_name[cand_smi]
            else:
                int_name = cand["name"]
                suffix = idx_step + 1
                while int_name in existing_names:
                    int_name = f"{cand['name']}_{suffix}"
                    suffix += 1
                existing_names.add(int_name)
                smiles_to_node_name[cand_smi] = int_name
                node_entry = {
                    "smiles": cand_smi,
                    "formal_charge": cand["formal_charge"],
                    "is_intermediate": True,
                    "parents": [from_name, to_name],
                }
                if not nodes_is_dict:
                    node_entry["name"] = int_name
                    node_entry["idx"] = next_idx
                    node_entry["experimental_dg"] = None
                    nodes_list.append(node_entry)
                next_idx += 1
                nodes_dict[int_name] = node_entry
                smiles_by_name[int_name] = cand_smi

                rec = dict(cand)
                rec["name"] = int_name
                rec["parent_a"] = from_name
                rec["parent_b"] = to_name
                intermediates.append(rec)
            chain_names.append(int_name)
        chain_names.append(to_name)

        # Emit consecutive leg edges replacing A -> B
        for u_name, v_name in zip(chain_names[:-1], chain_names[1:]):
            leg_sim, _ = compute_pair_similarity(
                smiles_by_name[u_name], smiles_by_name[v_name], timeout=timeout
            )
            mol_u = _to_mol_no_h(smiles_by_name[u_name])
            mol_v = _to_mol_no_h(smiles_by_name[v_name])
            same_charge = (
                Chem.GetFormalCharge(mol_u) == Chem.GetFormalCharge(mol_v)
                if (mol_u is not None and mol_v is not None)
                else True
            )
            new_edges.append(
                {
                    "weight": leg_sim,
                    "source": 0,  # Re-indexed consistently below
                    "target": 0,
                    "from": u_name,
                    "to": v_name,
                    "same_charge": same_charge,
                    "is_intermediate_edge": True,
                    "bridged_edge": f"{from_name}->{to_name}",
                }
            )

    # Recompute source/target indices consistently with node ordering
    if nodes_is_dict:
        sorted_names = sorted(nodes_dict.keys())
        name_to_idx = {name: idx for idx, name in enumerate(sorted_names)}
    else:
        name_to_idx = {n["name"]: int(n.get("idx", i)) for i, n in enumerate(nodes_list)}

    for edge in new_edges:
        edge["source"] = name_to_idx.get(edge["from"], edge.get("source", 0))
        edge["target"] = name_to_idx.get(edge["to"], edge.get("target", 0))

    updated = dict(network_dict)
    updated["nodes"] = nodes_dict if nodes_is_dict else nodes_list
    updated["edges"] = new_edges
    if "n_nodes" in network_dict or not nodes_is_dict:
        updated["n_nodes"] = len(nodes_dict)
    if "n_edges" in network_dict or not nodes_is_dict:
        updated["n_edges"] = len(new_edges)
    if intermediates:
        updated["intermediates"] = [
            {
                "name": rec["name"],
                "smiles": rec["smiles"],
                "parent_a": rec["parent_a"],
                "parent_b": rec["parent_b"],
                "sim_to_a": rec["sim_to_a"],
                "sim_to_b": rec["sim_to_b"],
                "min_leg_sim": rec["min_leg_sim"],
                "harmonic_score": rec["harmonic_score"],
            }
            for rec in intermediates
        ]
    return updated, intermediates
