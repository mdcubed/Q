"""Q vs OpenMM force-field parity harness.

Provides:
1. A clean Python 3 Q ``.top`` topology reader ported from ``src/Qgpu/topology.py``
   supporting both arithmetic (Amber/OpenFF) and geometric (OPLS) vdW rules,
   unlimited sphere/exclusion radii, and explicit 1-4 / exclusion pair extraction.
2. Full-precision Q binary ``.en`` and ``.re`` I/O helpers and a vacuum ``qprep``
   + ``qdyn`` runner (no SBC restraints, 999 A cutoffs, LRF off, FP64 nonbonded,
   zero-velocity/low-T 1-step force extraction, plus classical ``improper2``
   evaluation).
3. An OpenMM reference evaluator using
   ``interchange.to_openmm(combine_nonbonded_forces=False)`` with separate force
   groups for bonds, angles, proper torsions, improper torsions, vdW, vdW-14,
   Coulomb, and Coulomb-14, and optional injection of Q-rounded charges or full
   Q ``.top``-readback parameters.
4. Topology, energy, and force parity comparison helpers with configurable
   tolerances.
"""

from __future__ import annotations

import os
import re
import shutil
import struct
import subprocess
import tempfile
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ..settings.settings import BIN

KCAL_PER_MOL_TO_KJ_PER_MOL = 4.184
FS_TO_Q_INTERNAL_TIME = 0.020462  # md.f90: FS_TO_INTERNAL = 0.020462d0

EN_FIELDS: tuple[str, ...] = (
    "lambda",
    "total",
    "q_bond",
    "q_angle",
    "q_torsion",
    "q_improper",
    "qx_el",
    "qx_vdw",
    "qq_el",
    "qq_vdw",
    "qp_el",
    "qp_vdw",
    "qw_el",
    "qw_vdw",
    "restraint",
)

# Default FF-03 parity tolerances
DEFAULT_BONDED_ABS_TOL = 1.0e-4  # kcal/mol
DEFAULT_BONDED_REL_TOL = 1.0e-6
DEFAULT_NONBONDED_REL_TOL = 2.0e-5
DEFAULT_NONBONDED_ABS_FLOOR = 1.0e-6  # kcal/mol when energy ~ 0
DEFAULT_FORCE_ABS_TOL = 1.0e-3  # kcal/mol/A


# ---------------------------------------------------------------------------
# Binary .en and .re helpers
# ---------------------------------------------------------------------------


def read_en_records(en_path: str | Path, nstates: int = 1) -> dict[str, np.ndarray]:
    """Read Q6 binary ``.en`` records (int32 state + 15 float64 fields per state)."""
    raw = Path(en_path).read_bytes()
    per_frame: list[dict[str, float] | None] = [None] * nstates
    frames: list[list[dict[str, float]]] = []
    offset = 0
    while offset + 4 <= len(raw):
        reclen = struct.unpack_from("<i", raw, offset)[0]
        if offset + 8 + reclen > len(raw):
            break
        if reclen >= 124:
            state = struct.unpack_from("<i", raw, offset + 4)[0]
            vals = struct.unpack_from("<15d", raw, offset + 8)
            if 1 <= state <= nstates:
                per_frame[state - 1] = dict(zip(EN_FIELDS, vals))
                if state == nstates and all(r is not None for r in per_frame):
                    frames.append(per_frame)  # type: ignore[arg-type]
                    per_frame = [None] * nstates
        offset += 8 + reclen
    if not frames:
        raise ValueError(f"No EQ records found in {en_path}")
    return {
        k: np.asarray([[frame[s][k] for s in range(nstates)] for frame in frames], dtype=float)
        for k in EN_FIELDS
    }


def read_q_restart(re_path: str | Path, natoms: int) -> tuple[np.ndarray, np.ndarray]:
    """Read coordinates and velocities ``((N, 3), (N, 3))`` from a Q6 ``.re`` file."""
    raw = Path(re_path).read_bytes()
    nat3 = 3 * natoms
    expected_reclen = 4 + 8 * nat3

    rec1_len = struct.unpack_from("<i", raw, 0)[0]
    if rec1_len != expected_reclen:
        raise ValueError(
            f"Unexpected record 1 length {rec1_len} in {re_path} (expected {expected_reclen} for {natoms} atoms)"
        )
    nat_x = struct.unpack_from("<i", raw, 4)[0]
    if nat_x != nat3:
        raise ValueError(f"Expected nat3={nat3} in {re_path}, got {nat_x}")
    coords = np.frombuffer(raw, dtype="<f8", count=nat3, offset=8).reshape(natoms, 3).copy()

    off2 = 8 + rec1_len
    rec2_len = struct.unpack_from("<i", raw, off2)[0]
    if rec2_len != expected_reclen:
        raise ValueError(
            f"Unexpected record 2 length {rec2_len} in {re_path} (expected {expected_reclen})"
        )
    nat_v = struct.unpack_from("<i", raw, off2 + 4)[0]
    if nat_v != nat3:
        raise ValueError(f"Expected velocity nat3={nat3} in {re_path}, got {nat_v}")
    vels = np.frombuffer(raw, dtype="<f8", count=nat3, offset=off2 + 8).reshape(natoms, 3).copy()
    return coords, vels


def write_q_restart(re_path: str | Path, coords: np.ndarray, velocities: np.ndarray) -> Path:
    """Write a Q6 unformatted binary ``.re`` restart file for ``(N, 3)`` coords and velocities."""
    coords_arr = np.asarray(coords, dtype="<f8")
    vels_arr = np.asarray(velocities, dtype="<f8")
    if coords_arr.shape != vels_arr.shape or coords_arr.ndim != 2 or coords_arr.shape[1] != 3:
        raise ValueError(f"Invalid shapes coords={coords_arr.shape}, velocities={vels_arr.shape}")
    nat3 = coords_arr.size
    reclen = 4 + 8 * nat3
    buf = bytearray()
    for arr in (coords_arr, vels_arr):
        buf.extend(struct.pack("<i", reclen))
        buf.extend(struct.pack("<i", nat3))
        buf.extend(arr.reshape(-1).tobytes())
        buf.extend(struct.pack("<i", reclen))
    out = Path(re_path)
    out.write_bytes(bytes(buf))
    return out


# ---------------------------------------------------------------------------
# Q topology dataclasses and reader (ported from src/Qgpu/topology.py)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class QTopBond:
    """Topology bond entry (1-based atom indices)."""

    i: int
    j: int
    code: int


@dataclass(frozen=True)
class QTopAngle:
    """Topology angle entry (1-based atom indices)."""

    i: int
    j: int
    k: int
    code: int


@dataclass(frozen=True)
class QTopTorsion:
    """Topology proper-torsion entry (1-based atom indices)."""

    i: int
    j: int
    k: int
    l: int
    code: int


@dataclass(frozen=True)
class QTopImproper:
    """Topology improper-torsion entry (1-based atom indices)."""

    i: int
    j: int
    k: int
    l: int
    code: int


@dataclass(frozen=True)
class QTopAtomType:
    """Topology atom-type vdW and mass record."""

    mass: float
    avdw1: float
    bvdw1: float
    avdw2: float
    bvdw2: float
    avdw3: float
    bvdw3: float


@dataclass
class QTopology:
    """Parsed Q6 ``.top`` topology file."""

    header: dict[str, list[str]]
    natoms: int
    natoms_solute: int
    coords: np.ndarray
    atom_type_indices: list[int]
    bonds: list[QTopBond]
    nbonds_solute: int
    bond_codes: dict[int, tuple[float, float]]
    angles: list[QTopAngle]
    nangles_solute: int
    angle_codes: dict[int, tuple[float, float, float, float]]
    torsions: list[QTopTorsion]
    ntorsions_solute: int
    torsion_codes: dict[int, tuple[float, float, float, int]]
    impropers: list[QTopImproper]
    nimpropers_solute: int
    improper_type: int
    improper_codes: dict[int, tuple[float, float]]
    charges: np.ndarray
    vdw_rule: int
    scale_14: float
    coulomb_constant: float
    atom_types: dict[int, QTopAtomType]
    atom_type_names: list[str]
    raw_pair14: set[tuple[int, int]]
    exclusions: set[tuple[int, int]]
    residue_starts: list[int]
    residues: list[str]
    molecule_starts: list[int]
    solvent_type: int
    exclusion_radius: float | None = None
    solvent_radius: float | None = None
    excluded_atoms: list[bool] = field(default_factory=list)

    @property
    def effective_pair14(self) -> set[tuple[int, int]]:
        """1-4 pairs actually evaluated by ``qdyn`` (``list14 \\ listex``)."""
        return self.raw_pair14 - self.exclusions

    @property
    def raw_pair14_overlap(self) -> set[tuple[int, int]]:
        """Pairs present in both ``list14`` and ``listex`` (ring 1-2/1-3 overlaps)."""
        return self.raw_pair14 & self.exclusions

    @property
    def masses(self) -> np.ndarray:
        """Per-atom mass array ``(natoms,)`` in Da from topology atom types."""
        return np.asarray([self.atom_types[iac].mass for iac in self.atom_type_indices], dtype=float)


def _decode_neighbor_bits(bitstring: str, nat_solute: int, max_nbr_range: int = 25) -> set[tuple[int, int]]:
    """Decode Q's ``(max_nbr_range, nat_solute)`` packed neighbor bit matrix into 1-based pairs."""
    pairs: set[tuple[int, int]] = set()
    for atom_idx in range(nat_solute):
        chunk = bitstring[atom_idx * max_nbr_range : (atom_idx + 1) * max_nbr_range]
        i = atom_idx + 1
        for offset_idx, bit in enumerate(chunk):
            if bit == "1":
                j = i + offset_idx + 1
                pairs.add((i, j))
    return pairs


def read_q_topology(top_path: str | Path) -> QTopology:
    """Parse a Q6 ``.top`` topology file into a structured ``QTopology`` object.

    Cleanly ported from ``src/Qgpu/topology.py`` for Python 3 with support for
    both geometric (``vdw_rule=1``) and arithmetic (``vdw_rule=2``) vdW blocks,
    arbitrary sphere/exclusion radii, and full 1-4 / exclusion set extraction.
    """
    lines = Path(top_path).read_text(encoding="utf-8", errors="replace").splitlines()
    n_lines = len(lines)
    idx = 0

    def _collect_tokens(count: int) -> list[str]:
        nonlocal idx
        toks: list[str] = []
        while idx < n_lines and len(toks) < count:
            stripped = lines[idx].strip()
            idx += 1
            if stripped:
                toks.extend(stripped.split())
        if len(toks) < count:
            raise ValueError(f"Unexpected EOF in {top_path}: needed {count} tokens, got {len(toks)}")
        return toks

    def _collect_chars(count: int) -> str:
        nonlocal idx
        chunks: list[str] = []
        total = 0
        while idx < n_lines and total < count:
            s = lines[idx].strip()
            idx += 1
            if s:
                chunks.append(s)
                total += len(s)
        joined = "".join(chunks)
        if len(joined) < count:
            raise ValueError(f"Unexpected EOF in {top_path}: needed {count} bits, got {len(joined)}")
        return joined[:count]

    header: dict[str, list[str]] = {}
    natoms = 0
    natoms_solute = 0
    coords = np.zeros((0, 3), dtype=float)
    atom_type_indices: list[int] = []
    bonds: list[QTopBond] = []
    nbonds_solute = 0
    bond_codes: dict[int, tuple[float, float]] = {}
    angles: list[QTopAngle] = []
    nangles_solute = 0
    angle_codes: dict[int, tuple[float, float, float, float]] = {}
    torsions: list[QTopTorsion] = []
    ntorsions_solute = 0
    torsion_codes: dict[int, tuple[float, float, float, int]] = {}
    impropers: list[QTopImproper] = []
    nimpropers_solute = 0
    improper_type = 2
    improper_codes: dict[int, tuple[float, float]] = {}
    charges = np.zeros(0, dtype=float)
    vdw_rule = 2
    scale_14 = 0.833333
    coulomb_constant = 332.0637
    max_atyps = 0
    masses: list[float] = []
    avdw1: list[float] = []
    bvdw1: list[float] = []
    avdw2: list[float] = []
    bvdw2: list[float] = []
    avdw3: list[float] = []
    bvdw3: list[float] = []
    ngbr14_bits = ""
    ngbr14_long: list[tuple[int, int]] = []
    ngbr23_bits = ""
    ngbr23_long: list[tuple[int, int]] = []
    residue_starts: list[int] = []
    residues: list[str] = []
    molecule_starts: list[int] = []
    atom_type_names: list[str] = []
    solvent_type = 0
    exclusion_radius: float | None = None
    solvent_radius: float | None = None
    excluded_atoms: list[bool] = []

    in_header = True
    while idx < n_lines:
        line = lines[idx]
        idx += 1

        if "Total no. of atoms" in line:
            in_header = False
            parts = line.split()
            natoms = int(parts[0])
            natoms_solute = int(parts[1])
            toks = _collect_tokens(3 * natoms)
            coords = np.asarray([float(x) for x in toks[: 3 * natoms]], dtype=float).reshape(natoms, 3)
            continue

        if in_header:
            parts = line.split()
            if parts:
                header[parts[0]] = parts[1:]
            continue

        if "No. of integer atom codes" in line:
            n_iac = int(line.split()[0])
            toks = _collect_tokens(n_iac)
            atom_type_indices = [int(x) for x in toks[:n_iac]]
            continue

        if "No. of bonds" in line:
            parts = line.split()
            nbonds = int(parts[0])
            nbonds_solute = int(parts[1])
            if nbonds > 0:
                toks = _collect_tokens(3 * nbonds)
                bonds = [
                    QTopBond(int(toks[3 * k]), int(toks[3 * k + 1]), int(toks[3 * k + 2]))
                    for k in range(nbonds)
                ]
            continue

        if "No. of bond codes" in line:
            nbndcod = int(line.split()[0])
            for _ in range(nbndcod):
                parts = lines[idx].split()
                idx += 1
                bond_codes[int(parts[0])] = (float(parts[1]), float(parts[2]))
            continue

        if "No. of angles" in line:
            parts = line.split()
            nangles = int(parts[0])
            nangles_solute = int(parts[1])
            if nangles > 0:
                toks = _collect_tokens(4 * nangles)
                angles = [
                    QTopAngle(
                        int(toks[4 * k]),
                        int(toks[4 * k + 1]),
                        int(toks[4 * k + 2]),
                        int(toks[4 * k + 3]),
                    )
                    for k in range(nangles)
                ]
            continue

        if "No. of angle codes" in line:
            nangcod = int(line.split()[0])
            for _ in range(nangcod):
                parts = lines[idx].split()
                idx += 1
                ureyfk = float(parts[3]) if len(parts) > 3 else 0.0
                ureyr0 = float(parts[4]) if len(parts) > 4 else 0.0
                angle_codes[int(parts[0])] = (float(parts[1]), float(parts[2]), ureyfk, ureyr0)
            continue

        if "No. of torsions" in line:
            parts = line.split()
            ntors = int(parts[0])
            ntorsions_solute = int(parts[1])
            if ntors > 0:
                toks = _collect_tokens(5 * ntors)
                torsions = [
                    QTopTorsion(
                        int(toks[5 * k]),
                        int(toks[5 * k + 1]),
                        int(toks[5 * k + 2]),
                        int(toks[5 * k + 3]),
                        int(toks[5 * k + 4]),
                    )
                    for k in range(ntors)
                ]
            continue

        if "No. of torsion codes" in line:
            ntorcod = int(line.split()[0])
            for _ in range(ntorcod):
                parts = lines[idx].split()
                idx += 1
                torsion_codes[int(parts[0])] = (
                    float(parts[1]),
                    float(parts[2]),
                    float(parts[3]),
                    int(parts[4]),
                )
            continue

        if "No. of impropers" in line:
            parts = line.split()
            nimps = int(parts[0])
            nimpropers_solute = int(parts[1])
            if nimps > 0:
                toks = _collect_tokens(5 * nimps)
                impropers = [
                    QTopImproper(
                        int(toks[5 * k]),
                        int(toks[5 * k + 1]),
                        int(toks[5 * k + 2]),
                        int(toks[5 * k + 3]),
                        int(toks[5 * k + 4]),
                    )
                    for k in range(nimps)
                ]
            continue

        if "No. of improper codes" in line:
            parts = line.split()
            nimpcod = int(parts[0])
            improper_type = int(parts[1])
            for _ in range(nimpcod):
                parts = lines[idx].split()
                idx += 1
                improper_codes[int(parts[0])] = (float(parts[1]), float(parts[2]))
            continue

        if "No. of atomic charges" in line:
            n_crg = int(line.split()[0])
            if n_crg > 0:
                toks = _collect_tokens(n_crg)
                charges = np.asarray([float(x) for x in toks[:n_crg]], dtype=float)
            continue

        if "No. of atom types:" in line and "SYBYL" not in line:
            n_tac = int(line.split()[0])
            if n_tac > 0:
                atom_type_names = _collect_tokens(n_tac)[:n_tac]
            continue

        if "No. of atom types" in line and "SYBYL" not in line:
            max_atyps = int(line.split()[0])
            continue

        if "vdW combination rule" in line:
            vdw_rule = int(line.split()[0])
            continue

        if "Electrostatic 1-4 scaling factor" in line:
            parts = line.split()
            scale_14 = float(parts[0])
            coulomb_constant = float(parts[1])
            continue

        if line.strip().startswith("Masses:"):
            masses = [float(x) for x in _collect_tokens(max_atyps)]
            continue

        if line.strip().startswith(("sqrt (Aii) normal:", "R* normal:")):
            avdw1 = [float(x) for x in _collect_tokens(max_atyps)]
            continue

        if line.strip().startswith(("sqrt (Bii) normal:", "epsilon normal:")):
            bvdw1 = [float(x) for x in _collect_tokens(max_atyps)]
            continue

        if line.strip().startswith(("sqrt (Aii) polar:", "R* polar:")):
            avdw2 = [float(x) for x in _collect_tokens(max_atyps)]
            continue

        if line.strip().startswith(("sqrt (Bii) polar:", "epsilon polar:")):
            bvdw2 = [float(x) for x in _collect_tokens(max_atyps)]
            continue

        if line.strip().startswith(("sqrt (Aii) 1-4:", "R* 1-4:")):
            avdw3 = [float(x) for x in _collect_tokens(max_atyps)]
            continue

        if line.strip().startswith(("sqrt (Bii) 1-4:", "epsilon 1-4:")):
            bvdw3 = [float(x) for x in _collect_tokens(max_atyps)]
            continue

        if "No. of 1-4 neighbours" in line:
            if natoms_solute > 0:
                ngbr14_bits = _collect_chars(25 * natoms_solute)
            continue

        if "No. of long 1-4 nbrs" in line:
            n14long = int(line.split()[0])
            if n14long > 0:
                toks = _collect_tokens(2 * n14long)
                ngbr14_long = [
                    (min(int(toks[2 * k]), int(toks[2 * k + 1])), max(int(toks[2 * k]), int(toks[2 * k + 1])))
                    for k in range(n14long)
                ]
            continue

        if "No. of exclusions" in line:
            if natoms_solute > 0:
                ngbr23_bits = _collect_chars(25 * natoms_solute)
            continue

        if "No. of long exclusions" in line:
            nexlong = int(line.split()[0])
            if nexlong > 0:
                toks = _collect_tokens(2 * nexlong)
                ngbr23_long = [
                    (min(int(toks[2 * k]), int(toks[2 * k + 1])), max(int(toks[2 * k]), int(toks[2 * k + 1])))
                    for k in range(nexlong)
                ]
            continue

        if "No. of residues" in line:
            nres = int(line.split()[0])
            if nres > 0:
                residue_starts = [int(x) for x in _collect_tokens(nres)]
            continue

        if line.strip().startswith("Sequence:"):
            if residue_starts:
                residues = _collect_tokens(len(residue_starts))
            continue

        if "No. of separate molecules" in line:
            nmol = int(line.split()[0])
            if nmol > 0:
                molecule_starts = [int(x) for x in _collect_tokens(nmol)]
            continue

        if "solvent type" in line:
            solvent_type = int(line.split()[0])
            continue

        if "Exclusion, solvent radii" in line:
            parts = line.split()
            exclusion_radius = float(parts[0])
            solvent_radius = float(parts[1])
            continue

        if "No. of excluded atoms" in line:
            if natoms > 0:
                bits = _collect_chars(natoms)
                excluded_atoms = [ch == "T" for ch in bits]
            continue

    atom_types: dict[int, QTopAtomType] = {}
    for k in range(len(masses)):
        atom_types[k + 1] = QTopAtomType(
            mass=masses[k],
            avdw1=avdw1[k],
            bvdw1=bvdw1[k],
            avdw2=avdw2[k],
            bvdw2=bvdw2[k],
            avdw3=avdw3[k],
            bvdw3=bvdw3[k],
        )

    raw_pair14 = _decode_neighbor_bits(ngbr14_bits, natoms_solute) | set(ngbr14_long)
    exclusions = _decode_neighbor_bits(ngbr23_bits, natoms_solute) | set(ngbr23_long)

    return QTopology(
        header=header,
        natoms=natoms,
        natoms_solute=natoms_solute,
        coords=coords,
        atom_type_indices=atom_type_indices,
        bonds=bonds,
        nbonds_solute=nbonds_solute,
        bond_codes=bond_codes,
        angles=angles,
        nangles_solute=nangles_solute,
        angle_codes=angle_codes,
        torsions=torsions,
        ntorsions_solute=ntorsions_solute,
        torsion_codes=torsion_codes,
        impropers=impropers,
        nimpropers_solute=nimpropers_solute,
        improper_type=improper_type,
        improper_codes=improper_codes,
        charges=charges,
        vdw_rule=vdw_rule,
        scale_14=scale_14,
        coulomb_constant=coulomb_constant,
        atom_types=atom_types,
        atom_type_names=atom_type_names,
        raw_pair14=raw_pair14,
        exclusions=exclusions,
        residue_starts=residue_starts,
        residues=residues,
        molecule_starts=molecule_starts,
        solvent_type=solvent_type,
        exclusion_radius=exclusion_radius,
        solvent_radius=solvent_radius,
        excluded_atoms=excluded_atoms,
    )


# ---------------------------------------------------------------------------
# Q vacuum runner (qprep + qdyn)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class QVacuumResult:
    """Energies, forces, and topology extracted from a Q vacuum calculation."""

    topology: QTopology
    bond: float
    angle: float
    torsion: float
    improper: float
    el: float
    vdw: float
    total: float
    forces: np.ndarray
    qprep_stdout: str
    qdyn_stdout: str
    improper_precise: float | None = None
    missing_warnings: tuple[str, ...] = ()


def find_q_binary(name: str) -> Path:
    """Locate a Q6 binary (``qprep`` or ``qdyn``) from env overrides or ``BIN``."""
    env_val = os.environ.get(name.upper())
    candidates: list[Path] = []
    if env_val:
        candidates.append(Path(env_val))
    here = Path(__file__).resolve()
    candidates.extend(
        [
            BIN / name,
            here.parents[2] / "q6" / "bin" / "q6" / name,
            here.parents[4] / "Q" / "src" / "q6" / "bin" / "q6" / name,
        ]
    )
    for cand in candidates:
        if cand.is_file():
            return cand
    raise FileNotFoundError(f"Could not locate Q binary {name!r}; checked {candidates}")


def _build_fep_for_q_en(top: QTopology) -> str:
    """Build a 1-state ``.fep`` file placing all solute atoms into ``EQ(1)`` (excluding impropers).

    Note: ``md.f90:qimproper`` uses a harmonic improper form (``0.5*k*dphi**2``)
    whereas classical AMBER/OpenFF uses periodic ``improper2``. Therefore
    ``[change_impropers]`` is intentionally omitted so impropers stay on
    ``improper2`` (evaluated in classical ``E%p%improper`` and ``forces``).
    """
    lines = ["[FEP]", "states 1", "", "[atoms]"]
    for i in range(1, top.natoms + 1):
        lines.append(f"{i} {i}")

    if top.bond_codes and top.bonds:
        lines.extend(["", "[bond_types]"])
        for cid, (fk, r0) in sorted(top.bond_codes.items()):
            lines.append(f"{cid} {fk:.6f} {r0:.6f}")
        lines.extend(["", "[change_bonds]"])
        for b in top.bonds:
            lines.append(f"{b.i} {b.j} {b.code}")

    if top.angle_codes and top.angles:
        lines.extend(["", "[angle_types]"])
        for cid, (fk, theta0, _, _) in sorted(top.angle_codes.items()):
            lines.append(f"{cid} {fk:.6f} {theta0:.6f}")
        lines.extend(["", "[change_angles]"])
        for a in top.angles:
            lines.append(f"{a.i} {a.j} {a.k} {a.code}")

    if top.torsion_codes and top.torsions:
        lines.extend(["", "[torsion_types]"])
        for cid, (fk, mult, delta, paths) in sorted(top.torsion_codes.items()):
            fk_eff = fk / float(paths if paths else 1)
            lines.append(f"{cid} {fk_eff:.6f} {mult:.6f} {delta:.6f}")
        lines.extend(["", "[change_torsions]"])
        for t in top.torsions:
            lines.append(f"{t.i} {t.j} {t.k} {t.l} {t.code}")

    return "\n".join(lines) + "\n"


def _write_improper_only_prm(prm_path: Path, out_path: Path) -> None:
    """Create a copy of a ``.prm`` file with only ``[impropers]`` active (all other k/eps=0)."""
    lines = prm_path.read_text(encoding="utf-8", errors="replace").splitlines()
    out: list[str] = []
    section = ""
    for line in lines:
        s = line.strip()
        m = re.match(r"^\[([^]]+)\]", s)
        if m:
            section = m.group(1).lower()
            out.append(line)
            continue
        if not s or s.startswith(("!", "*", "#")):
            out.append(line)
            continue
        parts = s.split("!", 1)[0].split()
        if section == "atom_types" and len(parts) >= 7:
            out.append(f"{parts[0]:<10s} {parts[1]} 0.0 0.0 {parts[4]} 0.0 {parts[6]}")
        elif section == "bonds" and len(parts) >= 4:
            out.append(f"{parts[0]:<10s} {parts[1]:<10s} 0.0 {parts[3]}")
        elif section == "angles" and len(parts) >= 5:
            out.append(f"{parts[0]:<10s} {parts[1]:<10s} {parts[2]:<10s} 0.0 {parts[4]}")
        elif section == "torsions" and len(parts) >= 8:
            out.append(
                f"{parts[0]:<10s} {parts[1]:<10s} {parts[2]:<10s} {parts[3]:<10s} "
                f"0.0 {parts[5]} {parts[6]} {parts[7]}"
            )
        else:
            out.append(line)
    out_path.write_text("\n".join(out) + "\n", encoding="utf-8")


def _zero_lib_charges(lib_path: Path, out_path: Path) -> None:
    """Write a copy of ``.lib`` with all atomic charges zeroed (for isolated improper check)."""
    lines = lib_path.read_text(encoding="utf-8", errors="replace").splitlines()
    out: list[str] = []
    section = ""
    for line in lines:
        s = line.strip()
        if s.startswith("{"):
            out.append(re.sub(r"total charge\s+[-+\d.]+", "total charge 0.000000", line))
            section = ""
            continue
        m = re.match(r"^\[([^]]+)\]", s)
        if m:
            section = m.group(1).lower()
            out.append(line)
            continue
        if section == "atoms" and s and not s.startswith(("!", "*", "#")):
            parts = s.split()
            if len(parts) >= 4:
                out.append(f"{parts[0]:>4s}   {parts[1]:<10s}{parts[2]:<11s}  0.000000")
                continue
        out.append(line)
    out_path.write_text("\n".join(out) + "\n", encoding="utf-8")


def _make_vacuum_qdyn_inp(
    *,
    top_name: str,
    steps: int,
    stepsize: float = 0.001,
    final_re: str = "md.re",
    restart_re: str | None = None,
    fep_name: str | None = None,
    en_name: str | None = None,
    energy_final: bool = False,
    minimize_single_eval: bool = False,
    sphere_radius: float = 100.0,
) -> str:
    """Render a vacuum ``qdyn`` input deck (no restraints, 999 A cutoffs, LRF off, FP64)."""
    init_block = (
        f"restart                   {restart_re}\n"
        if restart_re
        else "random_seed               101\ninitial_temperature       1.0e-6\n"
    )
    min_block = (
        "minimize                  on\n"
        "minimize_method           fire\n"
        "max_minimize_steps        1\n"
        "minimize_tolerance        1.0e20\n"
        if minimize_single_eval
        else ""
    )
    fep_line = f"fep                       {fep_name}\n" if fep_name else ""
    en_line = f"energy                    {en_name}\n" if en_name else ""
    ef_line = "energy_final              on\n" if energy_final else ""
    lam_block = "\n[lambdas]\n1.0\n" if fep_name else ""
    md_init_block = (
        "random_seed               101\ninitial_temperature       1.0e-6\n"
        if not restart_re
        else ""
    )
    files_restart = f"restart                   {restart_re}\n" if restart_re else ""
    en_interval = 1 if en_name else 0
    return (
        f"[MD]\n"
        f"steps                     {steps}\n"
        f"stepsize                  {stepsize}\n"
        f"temperature               1.0e-6\n"
        f"bath_coupling             1.0e15\n"
        f"{md_init_block}"
        f"constrain_solvent         off\n"
        f"constrain_hydrogens       off\n"
        f"constrain_solute          off\n"
        f"lrf                       off\n"
        f"fast_nonbond              on\n"
        f"nb_precision              double\n"
        f"{min_block}\n"
        f"[cut-offs]\n"
        f"solute_solvent            999\n"
        f"solute_solute             999\n"
        f"solvent_solvent           999\n"
        f"q_atom                    999\n"
        f"lrf                       999\n\n"
        f"[sphere]\n"
        f"shell_force               0.0\n"
        f"shell_radius              {sphere_radius:.1f}\n\n"
        f"[intervals]\n"
        f"energy                    {en_interval}\n"
        f"{ef_line}"
        f"output                    1\n\n"
        f"[files]\n"
        f"topology                  {top_name}\n"
        f"{files_restart}"
        f"final                     {final_re}\n"
        f"{fep_line}"
        f"{en_line}"
        f"{lam_block}"
    )


def _check_qprep_missing(qprep_stdout: str) -> tuple[str, ...]:
    """Return any missing-parameter diagnostic lines from ``qprep`` output."""
    patterns = (
        "missing improper",
        "missing torsion",
        "missing angle",
        "missing bond",
        "not found",
        "missing parameter",
        ">>>>> error:",
    )
    hits: list[str] = []
    for line in qprep_stdout.splitlines():
        low = line.lower()
        if any(p in low for p in patterns):
            hits.append(line.strip())
    return tuple(hits)


def run_q_vacuum(
    lib_path: str | Path,
    prm_path: str | Path,
    pdb_path: str | Path,
    *,
    workdir: str | Path | None = None,
    qprep_bin: str | Path | None = None,
    qdyn_bin: str | Path | None = None,
    extra_lib_paths: Sequence[str | Path] = (),
    stepsize: float = 0.001,
    compute_improper_precise: bool = True,
) -> QVacuumResult:
    """Build a Q vacuum topology via ``qprep`` and evaluate energies and forces via ``qdyn``."""
    qprep = Path(qprep_bin) if qprep_bin else find_q_binary("qprep")
    qdyn = Path(qdyn_bin) if qdyn_bin else find_q_binary("qdyn")
    lib_src = Path(lib_path).resolve()
    prm_src = Path(prm_path).resolve()
    pdb_src = Path(pdb_path).resolve()

    def _run_in(wdir: Path) -> QVacuumResult:
        wdir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(lib_src, wdir / "lig.lib")
        shutil.copy2(prm_src, wdir / "lig.prm")
        shutil.copy2(pdb_src, wdir / "lig.pdb")
        rl_lines = []
        for idx_ex, ex_lib in enumerate(extra_lib_paths):
            dst = wdir / f"extra_{idx_ex}.lib"
            shutil.copy2(Path(ex_lib), dst)
            rl_lines.append(f"rl {dst.name}")
        rl_lines.append("rl lig.lib")

        qprep_script = (
            "\n".join(rl_lines)
            + "\nrprm lig.prm\nrp lig.pdb\n"
            + "boundary 1 0.0 0.0 0.0 100.0\n"
            + "maketop vac\nwritetop vac.top\nq\n"
        )
        prep_res = subprocess.run(
            [str(qprep)],
            input=qprep_script,
            cwd=str(wdir),
            capture_output=True,
            text=True,
            timeout=60,
        )
        prep_out = prep_res.stdout + prep_res.stderr
        if prep_res.returncode != 0 or "Topology successfully generated" not in prep_out:
            raise RuntimeError(f"qprep failed:\n{prep_out[-2500:]}")
        missing = _check_qprep_missing(prep_out)
        top = read_q_topology(wdir / "vac.top")

        # Pass 1: 1-state .fep for full float64 bond/angle/torsion/el/vdw via .en
        (wdir / "vac.fep").write_text(_build_fep_for_q_en(top), encoding="utf-8")
        (wdir / "md_en.inp").write_text(
            _make_vacuum_qdyn_inp(
                top_name="vac.top",
                steps=0,
                stepsize=stepsize,
                final_re="init_en.re",
                fep_name="vac.fep",
                en_name="vac.en",
                energy_final=True,
            ),
            encoding="utf-8",
        )
        res_en = subprocess.run(
            [str(qdyn), "md_en.inp"],
            cwd=str(wdir),
            capture_output=True,
            text=True,
            timeout=60,
        )
        out_en = res_en.stdout + res_en.stderr
        if res_en.returncode != 0 or "terminated normally" not in out_en:
            raise RuntimeError(f"qdyn (.en pass) failed:\n{out_en[-2500:]}")
        en = read_en_records(wdir / "vac.en", nstates=1)
        q_bond = float(en["q_bond"][0, 0])
        q_angle = float(en["q_angle"][0, 0])
        q_torsion = float(en["q_torsion"][0, 0])
        q_el = float(en["qq_el"][0, 0])
        q_vdw = float(en["qq_vdw"][0, 0])

        # Pass 2: classical run (no .fep) so improper2 runs; 0-step -> 1-step for exact forces
        (wdir / "md_0.inp").write_text(
            _make_vacuum_qdyn_inp(top_name="vac.top", steps=0, stepsize=stepsize, final_re="init.re"),
            encoding="utf-8",
        )
        res_0 = subprocess.run(
            [str(qdyn), "md_0.inp"], cwd=str(wdir), capture_output=True, text=True, timeout=60
        )
        out_0 = res_0.stdout + res_0.stderr
        if res_0.returncode != 0 or "terminated normally" not in out_0:
            raise RuntimeError(f"qdyn (step-0 classical) failed:\n{out_0[-2500:]}")

        _, v_init = read_q_restart(wdir / "init.re", top.natoms)
        (wdir / "md_1.inp").write_text(
            _make_vacuum_qdyn_inp(
                top_name="vac.top",
                steps=1,
                stepsize=stepsize,
                final_re="final.re",
                restart_re="init.re",
            ),
            encoding="utf-8",
        )
        res_1 = subprocess.run(
            [str(qdyn), "md_1.inp"], cwd=str(wdir), capture_output=True, text=True, timeout=60
        )
        out_1 = res_1.stdout + res_1.stderr
        if res_1.returncode != 0 or "terminated normally" not in out_1:
            raise RuntimeError(f"qdyn (step-1 forces) failed:\n{out_1[-2500:]}")
        _, v_after = read_q_restart(wdir / "final.re", top.natoms)
        dt_int = FS_TO_Q_INTERNAL_TIME * stepsize
        forces = (v_after - v_init) * top.masses[:, None] / dt_int

        m_sol = re.search(
            r"^\s*solute\s+([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)",
            out_0,
            re.MULTILINE,
        )
        if not m_sol:
            raise RuntimeError(f"Could not parse solute energy summary from qdyn:\n{out_0[-2000:]}")
        q_improper_log = float(m_sol.group(6))

        improper_precise: float | None = 0.0 if not top.impropers else None
        if compute_improper_precise and top.impropers:
            _zero_lib_charges(wdir / "lig.lib", wdir / "imp.lib")
            _write_improper_only_prm(wdir / "lig.prm", wdir / "imp.prm")
            imp_prep = "\n".join(
                [*(f"rl extra_{idx_ex}.lib" for idx_ex in range(len(extra_lib_paths))), "rl imp.lib"]
            ) + "\nrprm imp.prm\nrp lig.pdb\nboundary 1 0.0 0.0 0.0 100.0\nmaketop imp\nwritetop imp.top\nq\n"
            subprocess.run(
                [str(qprep)], input=imp_prep, cwd=str(wdir), capture_output=True, text=True, check=True
            )
            (wdir / "md_imp.inp").write_text(
                _make_vacuum_qdyn_inp(
                    top_name="imp.top",
                    steps=0,
                    stepsize=stepsize,
                    final_re="imp.re",
                    minimize_single_eval=True,
                ),
                encoding="utf-8",
            )
            res_imp = subprocess.run(
                [str(qdyn), "md_imp.inp"], cwd=str(wdir), capture_output=True, text=True, timeout=60
            )
            out_imp = res_imp.stdout + res_imp.stderr
            if res_imp.returncode != 0 or "terminated normally" not in out_imp:
                raise RuntimeError(f"qdyn (isolated improper) failed:\n{out_imp[-2500:]}")
            m_imp = re.search(r"Energy after minimization\s*=\s*([-+\d.Ee]+)", out_imp)
            if not m_imp:
                m_imp = re.search(r"Phase 2 final total energy:\s+([-+\d.Ee]+)", out_imp)
            if m_imp:
                improper_precise = float(m_imp.group(1))

        imp_val = improper_precise if improper_precise is not None else q_improper_log
        total = q_bond + q_angle + q_torsion + imp_val + q_el + q_vdw
        return QVacuumResult(
            topology=top,
            bond=q_bond,
            angle=q_angle,
            torsion=q_torsion,
            improper=imp_val,
            el=q_el,
            vdw=q_vdw,
            total=total,
            forces=forces,
            qprep_stdout=prep_out,
            qdyn_stdout=out_0,
            improper_precise=improper_precise,
            missing_warnings=missing,
        )

    if workdir is not None:
        return _run_in(Path(workdir))
    with tempfile.TemporaryDirectory() as tmp:
        return _run_in(Path(tmp))


# ---------------------------------------------------------------------------
# OpenMM reference evaluator
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class OpenMMReferenceResult:
    """Term-by-term energies, forces, charges, and exception sets from OpenMM."""

    bond: float
    angle: float
    proper: float
    improper: float
    el: float
    el14: float
    vdw: float
    vdw14: float
    total: float
    forces: np.ndarray
    charges: np.ndarray
    pair14: set[tuple[int, int]]
    exclusions: set[tuple[int, int]]
    bonds: set[tuple[int, int]]
    angles: set[tuple[int, int, int]]
    n_proper_terms: int
    n_improper_terms: int

    @property
    def el_total(self) -> float:
        return self.el + self.el14

    @property
    def vdw_total(self) -> float:
        return self.vdw + self.vdw14

    def to_dict(self) -> dict[str, Any]:
        """Serialize to JSON-compatible dictionary for offline cached test fixtures."""
        return {
            "bond": float(self.bond),
            "angle": float(self.angle),
            "proper": float(self.proper),
            "improper": float(self.improper),
            "el": float(self.el),
            "el14": float(self.el14),
            "vdw": float(self.vdw),
            "vdw14": float(self.vdw14),
            "total": float(self.total),
            "forces": self.forces.tolist(),
            "charges": self.charges.tolist(),
            "pair14": [list(p) for p in sorted(self.pair14)],
            "exclusions": [list(p) for p in sorted(self.exclusions)],
            "bonds": [list(b) for b in sorted(self.bonds)],
            "angles": [list(a) for a in sorted(self.angles)],
            "n_proper_terms": int(self.n_proper_terms),
            "n_improper_terms": int(self.n_improper_terms),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> OpenMMReferenceResult:
        """Reconstruct from a JSON-compatible dictionary."""
        return cls(
            bond=float(data["bond"]),
            angle=float(data["angle"]),
            proper=float(data["proper"]),
            improper=float(data["improper"]),
            el=float(data["el"]),
            el14=float(data["el14"]),
            vdw=float(data["vdw"]),
            vdw14=float(data["vdw14"]),
            total=float(data["total"]),
            forces=np.asarray(data["forces"], dtype=float),
            charges=np.asarray(data["charges"], dtype=float),
            pair14={(int(p[0]), int(p[1])) for p in data["pair14"]},
            exclusions={(int(p[0]), int(p[1])) for p in data["exclusions"]},
            bonds={(int(b[0]), int(b[1])) for b in data["bonds"]},
            angles={(int(a[0]), int(a[1]), int(a[2])) for a in data["angles"]},
            n_proper_terms=int(data["n_proper_terms"]),
            n_improper_terms=int(data["n_improper_terms"]),
        )


def _canon_bond(i: int, j: int) -> tuple[int, int]:
    return (i, j) if i < j else (j, i)


def _canon_angle(i: int, j: int, k: int) -> tuple[int, int, int]:
    return (i, j, k) if i < k else (k, j, i)


def evaluate_openmm_reference(
    interchange: Any,
    *,
    coords_angstrom: np.ndarray | None = None,
    charge_override: Sequence[float] | None = None,
    q_topology: QTopology | None = None,
) -> OpenMMReferenceResult:
    """Evaluate OpenMM reference energies, forces, and topology sets from an ``Interchange``.

    Args:
        interchange: OpenFF ``Interchange`` instance.
        coords_angstrom: Optional ``(N, 3)`` coordinates in Angstrom (defaults to
            ``q_topology.coords`` if ``q_topology`` is provided, else
            ``interchange.positions``).
        charge_override: Optional length-N sequence of Q-rounded charges to inject
            into both ``Electrostatics force`` and ``Electrostatics 1-4 force``.
        q_topology: Optional ``QTopology`` whose ``.top``-formatted coordinates,
            charges, bonded parameters, vdW parameters, ``scale_14``, and
            ``coulomb_constant`` are injected into OpenMM to isolate functional-form
            or converter bugs from ``topo.f90`` fixed-width formatting truncation.
    """
    import openmm
    from openff.units import unit as off_unit

    omm_sys = interchange.to_openmm(combine_nonbonded_forces=False)
    omm_combined = interchange.to_openmm(combine_nonbonded_forces=True)

    # Extract 1-based exception sets from combined NonbondedForce
    pair14: set[tuple[int, int]] = set()
    exclusions: set[tuple[int, int]] = set()
    for force in omm_combined.getForces():
        if isinstance(force, openmm.NonbondedForce):
            for ei in range(force.getNumExceptions()):
                p1, p2, qprod, _, eps = force.getExceptionParameters(ei)
                pair = _canon_bond(p1 + 1, p2 + 1)
                if abs(qprod._value) == 0.0 and abs(eps._value) == 0.0:
                    exclusions.add(pair)
                else:
                    pair14.add(pair)

    # Identify proper vs improper torsion count from Interchange collections
    n_proper = len(interchange.collections["ProperTorsions"].key_map) if "ProperTorsions" in interchange.collections else 0
    n_improper = (
        len(interchange.collections["ImproperTorsions"].key_map)
        if "ImproperTorsions" in interchange.collections
        else 0
    )

    # Replace single PeriodicTorsionForce with separate Proper and Improper PeriodicTorsionForces
    ptf_idx: int | None = None
    ptf_orig: openmm.PeriodicTorsionForce | None = None
    for fi, force in enumerate(omm_sys.getForces()):
        if isinstance(force, openmm.PeriodicTorsionForce):
            ptf_idx = fi
            ptf_orig = force
            break

    proper_force = openmm.PeriodicTorsionForce()
    proper_force.setName("ProperTorsionForce")
    improper_force = openmm.PeriodicTorsionForce()
    improper_force.setName("ImproperTorsionForce")

    if ptf_orig is not None:
        if ptf_orig.getNumTorsions() != n_proper + n_improper:
            raise ValueError(
                f"PeriodicTorsionForce has {ptf_orig.getNumTorsions()} terms, "
                f"expected {n_proper} proper + {n_improper} improper"
            )
        for ti in range(n_proper):
            proper_force.addTorsion(*ptf_orig.getTorsionParameters(ti))
        for ti in range(n_proper, ptf_orig.getNumTorsions()):
            improper_force.addTorsion(*ptf_orig.getTorsionParameters(ti))
        omm_sys.removeForce(ptf_idx)
        omm_sys.addForce(proper_force)
        omm_sys.addForce(improper_force)

    # Determine scale14 & charges for override
    elec_coll = interchange.collections.get("Electrostatics")
    scale14 = float(elec_coll.scale_14) if elec_coll is not None else 0.8333333333
    if q_topology is not None:
        scale14 = q_topology.scale_14

    if q_topology is not None:
        charges_to_use = np.asarray(q_topology.charges, dtype=float)
    elif charge_override is not None:
        charges_to_use = np.asarray(charge_override, dtype=float)
    else:
        charges_to_use = None

    # Inject Q-rounded charges or full Q .top parameters when requested
    bonds_set: set[tuple[int, int]] = set()
    angles_set: set[tuple[int, int, int]] = set()
    if q_topology is not None:
        bmap = {
            _canon_bond(b.i - 1, b.j - 1): q_topology.bond_codes[b.code]
            for b in q_topology.bonds
        }
        amap = {
            _canon_angle(a.i - 1, a.j - 1, a.k - 1): q_topology.angle_codes[a.code]
            for a in q_topology.angles
        }
        # Note: OpenMM CustomBondForce 'Electrostatics 1-4 force' uses 138.935456 kJ/mol*nm/e^2
        # == 1389.35456 kJ/mol*A/e^2 == 332.063708... kcal/mol*A/e^2.
        omm_coul_kcal = 1389.35456 / KCAL_PER_MOL_TO_KJ_PER_MOL
        coul_ratio = q_topology.coulomb_constant / omm_coul_kcal
    else:
        bmap = {}
        amap = {}
        coul_ratio = 1.0

    group_names: dict[int, str] = {}
    next_group = 0
    for force in list(omm_sys.getForces()):
        if isinstance(force, openmm.CMMotionRemover):
            continue
        force.setForceGroup(next_group)
        fname = force.getName()
        group_names[next_group] = fname
        next_group += 1

        if isinstance(force, openmm.CustomNonbondedForce):
            force.setNonbondedMethod(openmm.CustomNonbondedForce.NoCutoff)
            if q_topology is not None and fname == "vdW force":
                for atom_idx, iac in enumerate(q_topology.atom_type_indices):
                    at = q_topology.atom_types[iac]
                    if q_topology.vdw_rule == 2:
                        sig_nm = (2.0 * at.avdw1 / (2.0 ** (1.0 / 6.0))) * 0.1
                        eps_kj = at.bvdw1 * KCAL_PER_MOL_TO_KJ_PER_MOL
                        force.setParticleParameters(atom_idx, [sig_nm, eps_kj])
        elif isinstance(force, openmm.NonbondedForce):
            force.setNonbondedMethod(openmm.NonbondedForce.NoCutoff)
            if charges_to_use is not None:
                scale_q = np.sqrt(coul_ratio) if q_topology is not None else 1.0
                for atom_idx, q in enumerate(charges_to_use):
                    force.setParticleParameters(atom_idx, float(q) * scale_q, 1.0, 0.0)
        elif isinstance(force, openmm.HarmonicBondForce):
            for bi in range(force.getNumBonds()):
                i, j, r0, fk = force.getBondParameters(bi)
                bonds_set.add(_canon_bond(i + 1, j + 1))
                if q_topology is not None:
                    qfk, qr0 = bmap[_canon_bond(i, j)]
                    force.setBondParameters(
                        bi,
                        i,
                        j,
                        qr0 * openmm.unit.angstrom,
                        qfk * openmm.unit.kilocalories_per_mole / openmm.unit.angstrom**2,
                    )
        elif isinstance(force, openmm.HarmonicAngleForce):
            for ai in range(force.getNumAngles()):
                i, j, k, a0, fk = force.getAngleParameters(ai)
                angles_set.add(_canon_angle(i + 1, j + 1, k + 1))
                if q_topology is not None:
                    qfk, qa0, _, _ = amap[_canon_angle(i, j, k)]
                    force.setAngleParameters(
                        ai,
                        i,
                        j,
                        k,
                        np.deg2rad(qa0) * openmm.unit.radian,
                        qfk * openmm.unit.kilocalories_per_mole / openmm.unit.radian**2,
                    )
        elif isinstance(force, openmm.PeriodicTorsionForce):
            if q_topology is not None:
                if fname == "ProperTorsionForce":
                    tor_lookup: dict[tuple[tuple[int, int, int, int], int], list[tuple[float, float]]] = {}
                    for qt in q_topology.torsions:
                        qfk, qmult, qdelta, qpaths = q_topology.torsion_codes[qt.code]
                        key_ab = (qt.i - 1, qt.j - 1, qt.k - 1, qt.l - 1)
                        key_rev = (qt.l - 1, qt.k - 1, qt.j - 1, qt.i - 1)
                        canon = key_ab if key_ab <= key_rev else key_rev
                        eff_per = int(round(abs(qmult)))
                        eff_delta = (-qdelta) % 360.0 if qmult < 0 else qdelta % 360.0
                        eff_fk = qfk / float(qpaths if qpaths else 1)
                        tor_lookup.setdefault((canon, eff_per), []).append((eff_fk, eff_delta))
                    for ti in range(force.getNumTorsions()):
                        a, b, c, d, per, phase, fk = force.getTorsionParameters(ti)
                        canon = (a, b, c, d) if (a, b, c, d) <= (d, c, b, a) else (d, c, b, a)
                        matches = tor_lookup.get((canon, int(per)))
                        if matches:
                            fk_kcal, ph_deg = matches.pop(0)
                        else:
                            fk_kcal = round(fk.value_in_unit(openmm.unit.kilocalories_per_mole), 3)
                            ph_deg = round(phase.value_in_unit(openmm.unit.degree), 3)
                        force.setTorsionParameters(
                            ti,
                            a,
                            b,
                            c,
                            d,
                            per,
                            np.deg2rad(ph_deg) * openmm.unit.radian,
                            fk_kcal * openmm.unit.kilocalories_per_mole,
                        )
                else:
                    for ti in range(force.getNumTorsions()):
                        a, b, c, d, per, phase, fk = force.getTorsionParameters(ti)
                        fk_kcal = round(fk.value_in_unit(openmm.unit.kilocalories_per_mole), 3)
                        ph_deg = round(phase.value_in_unit(openmm.unit.degree), 3)
                        force.setTorsionParameters(
                            ti,
                            a,
                            b,
                            c,
                            d,
                            per,
                            np.deg2rad(ph_deg) * openmm.unit.radian,
                            fk_kcal * openmm.unit.kilocalories_per_mole,
                        )
        elif isinstance(force, openmm.CustomBondForce):
            if fname == "Electrostatics 1-4 force" and charges_to_use is not None:
                for bi in range(force.getNumBonds()):
                    p1, p2, _ = force.getBondParameters(bi)
                    qq = float(charges_to_use[p1]) * float(charges_to_use[p2]) * scale14 * coul_ratio
                    force.setBondParameters(bi, p1, p2, [qq])
            elif fname == "vdW 1-4 force" and q_topology is not None and q_topology.vdw_rule == 2:
                for bi in range(force.getNumBonds()):
                    p1, p2, _ = force.getBondParameters(bi)
                    at1 = q_topology.atom_types[q_topology.atom_type_indices[p1]]
                    at2 = q_topology.atom_types[q_topology.atom_type_indices[p2]]
                    sig14_nm = ((at1.avdw3 + at2.avdw3) / (2.0 ** (1.0 / 6.0))) * 0.1
                    eps14_kj = np.sqrt(at1.bvdw3 * at2.bvdw3) * KCAL_PER_MOL_TO_KJ_PER_MOL
                    force.setBondParameters(bi, p1, p2, [sig14_nm, eps14_kj])

    if coords_angstrom is not None:
        pos_a = np.asarray(coords_angstrom, dtype=float)
    elif q_topology is not None:
        pos_a = q_topology.coords
    else:
        pos_a = interchange.positions.m_as(off_unit.angstrom)

    ctx = openmm.Context(
        omm_sys,
        openmm.VerletIntegrator(0.001),
        openmm.Platform.getPlatformByName("Reference"),
    )
    ctx.setPositions(pos_a * openmm.unit.angstrom)

    energies_by_name: dict[str, float] = {}
    for grp, fname in group_names.items():
        st = ctx.getState(getEnergy=True, groups={grp})
        energies_by_name[fname] = st.getPotentialEnergy().value_in_unit(openmm.unit.kilocalories_per_mole)

    st_all = ctx.getState(getEnergy=True, getForces=True)
    forces = st_all.getForces(asNumpy=True).value_in_unit(
        openmm.unit.kilocalories_per_mole / openmm.unit.angstrom
    )
    total = st_all.getPotentialEnergy().value_in_unit(openmm.unit.kilocalories_per_mole)

    final_charges = charges_to_use
    if final_charges is None:
        if elec_coll is not None:
            final_charges = np.asarray(
                [float(c.m_as(off_unit.elementary_charge)) for c in elec_coll.charges.values()],
                dtype=float,
            )
        else:
            final_charges = np.zeros(pos_a.shape[0], dtype=float)

    return OpenMMReferenceResult(
        bond=energies_by_name.get("HarmonicBondForce", 0.0),
        angle=energies_by_name.get("HarmonicAngleForce", 0.0),
        proper=energies_by_name.get("ProperTorsionForce", 0.0),
        improper=energies_by_name.get("ImproperTorsionForce", 0.0),
        el=energies_by_name.get("Electrostatics force", 0.0),
        el14=energies_by_name.get("Electrostatics 1-4 force", 0.0),
        vdw=energies_by_name.get("vdW force", 0.0),
        vdw14=energies_by_name.get("vdW 1-4 force", 0.0),
        total=total,
        forces=np.asarray(forces, dtype=float),
        charges=final_charges,
        pair14=pair14,
        exclusions=exclusions,
        bonds=bonds_set,
        angles=angles_set,
        n_proper_terms=n_proper,
        n_improper_terms=n_improper,
    )


# ---------------------------------------------------------------------------
# Topology & energy/force comparison
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TopologyComparison:
    """Term-by-term and pair-list comparison between Q ``.top`` and OpenMM."""

    natoms_match: bool
    bonds_match: bool
    angles_match: bool
    torsion_count_match: bool
    improper_count_match: bool
    exclusions_match: bool
    pair14_match: bool
    raw_pair14_overlap_count: int
    max_abs_charge_diff: float
    rms_charge_diff: float
    details: dict[str, Any] = field(default_factory=dict)

    @property
    def passed(self) -> bool:
        return (
            self.natoms_match
            and self.bonds_match
            and self.angles_match
            and self.torsion_count_match
            and self.improper_count_match
            and self.exclusions_match
            and self.pair14_match
        )


def compare_topology(
    q_top: QTopology,
    omm_ref: OpenMMReferenceResult,
) -> TopologyComparison:
    """Compare Q topology bonds, angles, torsions, impropers, charges, 1-4, and exclusions vs OpenMM."""
    q_bonds = {_canon_bond(b.i, b.j) for b in q_top.bonds}
    q_angles = {_canon_angle(a.i, a.j, a.k) for a in q_top.angles}
    dq = q_top.charges - omm_ref.charges
    max_dq = float(np.max(np.abs(dq))) if dq.size else 0.0
    rms_dq = float(np.sqrt(np.mean(dq**2))) if dq.size else 0.0

    ex_missing = sorted(omm_ref.exclusions - q_top.exclusions)
    ex_extra = sorted(q_top.exclusions - omm_ref.exclusions)
    p14_missing = sorted(omm_ref.pair14 - q_top.effective_pair14)
    p14_extra = sorted(q_top.effective_pair14 - omm_ref.pair14)

    return TopologyComparison(
        natoms_match=(q_top.natoms == omm_ref.charges.size),
        bonds_match=(q_bonds == omm_ref.bonds and len(q_top.bonds) == len(omm_ref.bonds)),
        angles_match=(q_angles == omm_ref.angles and len(q_top.angles) == len(omm_ref.angles)),
        torsion_count_match=(len(q_top.torsions) == omm_ref.n_proper_terms),
        improper_count_match=(len(q_top.impropers) == omm_ref.n_improper_terms),
        exclusions_match=(q_top.exclusions == omm_ref.exclusions),
        pair14_match=(q_top.effective_pair14 == omm_ref.pair14),
        raw_pair14_overlap_count=len(q_top.raw_pair14_overlap),
        max_abs_charge_diff=max_dq,
        rms_charge_diff=rms_dq,
        details={
            "q_nbonds": len(q_top.bonds),
            "omm_nbonds": len(omm_ref.bonds),
            "q_nangles": len(q_top.angles),
            "omm_nangles": len(omm_ref.angles),
            "q_ntorsions": len(q_top.torsions),
            "omm_ntorsions": omm_ref.n_proper_terms,
            "q_nimpropers": len(q_top.impropers),
            "omm_nimpropers": omm_ref.n_improper_terms,
            "exclusions_missing_in_q": ex_missing,
            "exclusions_extra_in_q": ex_extra,
            "pair14_missing_in_q": p14_missing,
            "pair14_extra_in_q": p14_extra,
            "raw_pair14_overlap": sorted(q_top.raw_pair14_overlap),
        },
    )


@dataclass(frozen=True)
class TermDiff:
    """Difference between Q and OpenMM for a single energy term."""

    q_val: float
    omm_val: float
    abs_diff: float
    rel_diff: float


@dataclass(frozen=True)
class EnergyParityReport:
    """Parity comparison between Q vacuum output and OpenMM reference."""

    ligand_name: str
    topology_check: TopologyComparison
    terms_top_readback: dict[str, TermDiff]
    terms_charge_injected: dict[str, TermDiff]
    terms_raw: dict[str, TermDiff]
    max_force_diff_top_readback: float
    max_force_diff_charge_injected: float
    max_force_diff_raw: float
    charge_rounding_delta_el: float
    passed_top_readback: bool
    passed_charge_injected: bool
    failures: tuple[str, ...] = ()


def _term_diff(q_val: float, omm_val: float) -> TermDiff:
    abs_d = abs(q_val - omm_val)
    denom = max(abs(omm_val), abs(q_val), 1.0e-12)
    return TermDiff(q_val=q_val, omm_val=omm_val, abs_diff=abs_d, rel_diff=abs_d / denom)


def _check_term_diffs(
    q_res: QVacuumResult,
    omm_res: OpenMMReferenceResult,
    *,
    bonded_abs_tol: float,
    bonded_rel_tol: float,
    nonbonded_rel_tol: float,
    nonbonded_abs_floor: float,
    force_abs_tol: float,
) -> tuple[dict[str, TermDiff], float, list[str]]:
    diffs = {
        "bond": _term_diff(q_res.bond, omm_res.bond),
        "angle": _term_diff(q_res.angle, omm_res.angle),
        "torsion": _term_diff(q_res.torsion, omm_res.proper),
        "improper": _term_diff(q_res.improper, omm_res.improper),
        "el": _term_diff(q_res.el, omm_res.el_total),
        "vdw": _term_diff(q_res.vdw, omm_res.vdw_total),
        "total": _term_diff(q_res.total, omm_res.total),
    }
    failures: list[str] = []
    for k in ("bond", "angle", "torsion", "improper"):
        d = diffs[k]
        if d.abs_diff > bonded_abs_tol and d.rel_diff > bonded_rel_tol:
            failures.append(
                f"{k}: |dE|={d.abs_diff:.3e} (rel={d.rel_diff:.3e}) > "
                f"tol({bonded_abs_tol:.1e}, rel={bonded_rel_tol:.1e})"
            )
    for k in ("el", "vdw"):
        d = diffs[k]
        if d.abs_diff > nonbonded_abs_floor and d.rel_diff > nonbonded_rel_tol:
            failures.append(
                f"{k}: |dE|={d.abs_diff:.3e} (rel={d.rel_diff:.3e}) > tol(rel={nonbonded_rel_tol:.1e})"
            )
    max_df = float(np.max(np.abs(q_res.forces - omm_res.forces))) if q_res.forces.size else 0.0
    if max_df > force_abs_tol:
        failures.append(f"forces: max|dF|={max_df:.3e} > tol={force_abs_tol:.1e}")
    return diffs, max_df, failures


def compare_q_vs_openmm(
    ligand_name: str,
    q_res: QVacuumResult,
    omm_raw: OpenMMReferenceResult,
    omm_charge_injected: OpenMMReferenceResult,
    omm_top_readback: OpenMMReferenceResult,
    *,
    bonded_abs_tol: float = DEFAULT_BONDED_ABS_TOL,
    bonded_rel_tol: float = DEFAULT_BONDED_REL_TOL,
    nonbonded_rel_tol: float = DEFAULT_NONBONDED_REL_TOL,
    nonbonded_abs_floor: float = DEFAULT_NONBONDED_ABS_FLOOR,
    force_abs_tol: float = DEFAULT_FORCE_ABS_TOL,
) -> EnergyParityReport:
    """Compare Q vacuum results against raw, charge-injected, and ``.top``-readback OpenMM references."""
    topo_chk = compare_topology(q_res.topology, omm_raw)
    diffs_top, df_top, fails_top = _check_term_diffs(
        q_res,
        omm_top_readback,
        bonded_abs_tol=bonded_abs_tol,
        bonded_rel_tol=bonded_rel_tol,
        nonbonded_rel_tol=nonbonded_rel_tol,
        nonbonded_abs_floor=nonbonded_abs_floor,
        force_abs_tol=force_abs_tol,
    )
    diffs_chg, df_chg, fails_chg = _check_term_diffs(
        q_res,
        omm_charge_injected,
        bonded_abs_tol=bonded_abs_tol,
        bonded_rel_tol=bonded_rel_tol,
        nonbonded_rel_tol=nonbonded_rel_tol,
        nonbonded_abs_floor=nonbonded_abs_floor,
        force_abs_tol=force_abs_tol,
    )
    diffs_raw, df_raw, _ = _check_term_diffs(
        q_res,
        omm_raw,
        bonded_abs_tol=bonded_abs_tol,
        bonded_rel_tol=bonded_rel_tol,
        nonbonded_rel_tol=nonbonded_rel_tol,
        nonbonded_abs_floor=nonbonded_abs_floor,
        force_abs_tol=force_abs_tol,
    )
    if not topo_chk.passed:
        fails_top.append(f"topology mismatch: {topo_chk.details}")
    if q_res.missing_warnings:
        fails_top.append(f"qprep warnings: {q_res.missing_warnings}")

    charge_delta_el = abs(omm_charge_injected.el_total - omm_raw.el_total)
    return EnergyParityReport(
        ligand_name=ligand_name,
        topology_check=topo_chk,
        terms_top_readback=diffs_top,
        terms_charge_injected=diffs_chg,
        terms_raw=diffs_raw,
        max_force_diff_top_readback=df_top,
        max_force_diff_charge_injected=df_chg,
        max_force_diff_raw=df_raw,
        charge_rounding_delta_el=charge_delta_el,
        passed_top_readback=(len(fails_top) == 0),
        passed_charge_injected=(len(fails_chg) == 0 and topo_chk.passed and not q_res.missing_warnings),
        failures=tuple(fails_top),
    )


def evaluate_qparameter_set_parity(
    qparams: Any,
    interchange: Any,
    *,
    workdir: str | Path | None = None,
    qprep_bin: str | Path | None = None,
    qdyn_bin: str | Path | None = None,
) -> EnergyParityReport:
    """Serialize a ``QParameterSet`` (or call FF-02 writer if available), run Q, and compare vs OpenMM."""
    try:
        from . import smirnoff_q  # type: ignore[attr-defined]
    except ImportError:
        smirnoff_q = None

    def _run_in(wdir: Path) -> EnergyParityReport:
        wdir.mkdir(parents=True, exist_ok=True)
        lib_path = wdir / f"{qparams.ligand_name}.lib"
        prm_path = wdir / f"{qparams.ligand_name}.prm"
        pdb_path = wdir / f"{qparams.ligand_name}.pdb"

        if smirnoff_q is not None and hasattr(smirnoff_q, "write_q_files"):
            smirnoff_q.write_q_files(qparams, wdir)
        elif smirnoff_q is not None and hasattr(smirnoff_q, "write_lib") and hasattr(smirnoff_q, "write_prm"):
            smirnoff_q.write_lib(qparams, lib_path)
            smirnoff_q.write_prm(qparams, prm_path)
            if hasattr(smirnoff_q, "write_pdb"):
                smirnoff_q.write_pdb(qparams, pdb_path)
            else:
                write_pdb_from_qparams(qparams, pdb_path)
        else:
            write_q_files_from_param_set(qparams, lib_path, prm_path, pdb_path)

        q_res = run_q_vacuum(
            lib_path,
            prm_path,
            pdb_path,
            workdir=wdir / "q_run",
            qprep_bin=qprep_bin,
            qdyn_bin=qdyn_bin,
        )
        omm_raw = evaluate_openmm_reference(interchange, coords_angstrom=q_res.topology.coords)
        omm_chg = evaluate_openmm_reference(
            interchange,
            coords_angstrom=q_res.topology.coords,
            charge_override=q_res.topology.charges,
        )
        omm_top = evaluate_openmm_reference(interchange, q_topology=q_res.topology)
        return compare_q_vs_openmm(qparams.ligand_name, q_res, omm_raw, omm_chg, omm_top)

    if workdir is not None:
        return _run_in(Path(workdir))
    with tempfile.TemporaryDirectory() as tmp:
        return _run_in(Path(tmp))


def write_pdb_from_qparams(qparams: Any, pdb_path: str | Path) -> Path:
    """Write a Q-compatible PDB file from a ``QParameterSet``."""
    lines: list[str] = []
    for atom in qparams.atoms:
        x, y, z = atom.coords
        aname = atom.name
        aname_col = f" {aname:<3s}" if len(aname) < 4 else f"{aname:<4s}"
        lines.append(
            f"HETATM{atom.index + 1:5d} {aname_col} {qparams.residue_name:<4s}  "
            f"{1:4d}    {x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00          {atom.element:>2s}"
        )
    lines.append("END")
    out = Path(pdb_path)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


def write_q_files_from_param_set(
    qparams: Any,
    lib_path: str | Path,
    prm_path: str | Path,
    pdb_path: str | Path,
) -> None:
    """Fallback high-precision writer for ``QParameterSet`` used when testing Commit-1 dataclasses."""
    charge_sum = sum(a.charge for a in qparams.atoms)
    lib_lines = [
        f"{{{qparams.residue_name}}}    ! atoms no {len(qparams.atoms)}   total charge {charge_sum:.6f}",
        "",
        "[info]",
        " SYBYLtype RESIDUE",
        "",
        "[atoms]",
    ]
    for a in qparams.atoms:
        lib_lines.append(f"{a.index + 1:>4d}   {a.name:<10s}{a.type:<11s}{a.charge:>10.6f}")
    lib_lines.extend(["", "[bonds]"])
    for b in qparams.bonds:
        ai = qparams.atoms[b.atoms[0]].name
        aj = qparams.atoms[b.atoms[1]].name
        lib_lines.append(f"{ai:<10s}{aj}")
    if qparams.impropers:
        lib_lines.extend(["", "[impropers]"])
        for imp in qparams.impropers:
            names = [qparams.atoms[idx].name for idx in imp.atoms]
            lib_lines.append(f"{names[0]:<10s}{names[1]:<10s}{names[2]:<10s}{names[3]}")
    Path(lib_path).write_text("\n".join(lib_lines) + "\n", encoding="utf-8")

    opts = qparams.options
    prm_lines = [
        "[options]",
        f"name                           {opts.name}",
        f"type                           {opts.ff_type}",
        f"vdw_rule                       {opts.vdw_rule}",
        f"scale_14                       {opts.scale_14:.6f}",
        f"coulomb_constant               {opts.coulomb_constant:.4f}",
        f"switch_atoms                   {'on' if opts.switch_atoms else 'off'}",
        f"improper_potential             {opts.improper_potential}",
        f"improper_definition            {opts.improper_definition}",
        "",
        "[atom_types]",
        "! Ligand vdW parameters",
    ]
    seen_types: set[str] = set()
    for a in qparams.atoms:
        if a.type in seen_types:
            continue
        seen_types.add(a.type)
        prm_lines.append(
            f"{a.type:<8s} {a.rmin_half:12.6f} 0.0 {a.eps:14.8e} "
            f"{a.rmin_half:12.6f} {a.eps14:14.8e} {a.mass:10.5f}"
        )
    prm_lines.extend(["! End ligand vdW parameters", "", "[bonds]", "! Ligand bond parameters"])
    for b in qparams.bonds:
        ti = qparams.atoms[b.atoms[0]].type
        tj = qparams.atoms[b.atoms[1]].type
        prm_lines.append(f"{ti:<10s} {tj:<10s} {b.k:12.4f} {b.r0:10.5f}")
    prm_lines.extend(["! End ligand bond parameters", "", "[angles]", "! Ligand angle parameters"])
    for ang in qparams.angles:
        ti, tj, tk = (qparams.atoms[idx].type for idx in ang.atoms)
        prm_lines.append(f"{ti:<10s} {tj:<10s} {tk:<10s} {ang.k:12.4f} {ang.theta0:10.4f}")
    prm_lines.extend(["! End ligand angle parameters", "", "[torsions]", "! Ligand torsion parameters"])
    for tor in qparams.propers:
        ti, tj, tk, tl = (qparams.atoms[idx].type for idx in tor.atoms)
        for tidx, term in enumerate(tor.terms):
            is_cont = tidx < len(tor.terms) - 1
            per = -term.periodicity if is_cont else term.periodicity
            phase = (-term.phase) % 360.0 if is_cont else (term.phase % 360.0)
            prm_lines.append(
                f"{ti:<10s} {tj:<10s} {tk:<10s} {tl:<10s} "
                f"{term.k:12.6f} {per:4d}.0 {phase:10.3f} {term.idivf:6.1f}"
            )
    prm_lines.extend(["! End ligand torsion parameters", "", "[impropers]", "! Ligand improper parameters"])
    seen_imp: set[tuple[str, ...]] = set()
    for imp in qparams.impropers:
        types = tuple(qparams.atoms[idx].type for idx in imp.atoms)
        canon = tuple(sorted(types))
        if canon in seen_imp:
            continue
        seen_imp.add(canon)
        prm_lines.append(
            f"{types[0]:<10s} {types[1]:<10s} {types[2]:<10s} {types[3]:<10s} "
            f"{imp.k:12.6f} {imp.phase:10.3f}"
        )
    prm_lines.append("! End ligand improper parameters")
    Path(prm_path).write_text("\n".join(prm_lines) + "\n", encoding="utf-8")
    write_pdb_from_qparams(qparams, pdb_path)


def build_qparameter_set_from_interchange(
    molecule: Any,
    interchange: Any,
    ligand_name: str,
    *,
    residue_name: str = "LIG",
    offxml_name: str = "openff_unconstrained-2.3.0.offxml",
) -> Any:
    """Construct a ``QParameterSet`` directly from an OpenFF ``Molecule`` + ``Interchange``.

    Useful in parity tests for validating ``QParameterSet`` and ``parity.py``
    independently of FF-02's builder implementation.
    """
    from collections import defaultdict

    from openff.units import unit as off_unit

    from .smirnoff_q import (
        QAngle,
        QAtom,
        QBond,
        QImproper,
        QOptions,
        QParameterSet,
        QProperTerm,
        QProperTorsion,
        QProvenance,
    )

    def _base36(val: int) -> str:
        digits = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
        if val == 0:
            return "0"
        out = []
        while val:
            val, rem = divmod(val, 36)
            out.append(digits[rem])
        return "".join(reversed(out))

    def _atom_name(sym: str, one_based_idx: int) -> str:
        cand = f"{sym}{one_based_idx}"
        if len(cand) <= 4:
            return cand
        return f"{sym}{_base36(one_based_idx)}"[:4]

    coords = molecule.conformers[0].m_as(off_unit.angstrom)
    elec = interchange.collections["Electrostatics"]
    charges_raw = np.asarray(
        [float(elec.charges[k].m_as(off_unit.elementary_charge)) for k in sorted(elec.charges, key=lambda x: x.atom_indices[0])],
        dtype=float,
    )
    net_q = round(float(charges_raw.sum()))
    # Largest-remainder 6-decimal rounding preserving exact integer sum
    scale = 10**6
    scaled = charges_raw * scale
    floored = np.floor(scaled).astype(np.int64)
    rem_units = int(net_q * scale - floored.sum())
    order = np.argsort(-(scaled - floored), kind="stable")
    floored[order[:rem_units]] += 1
    charges = floored.astype(float) / scale

    vdw_coll = interchange.collections["vdW"]
    vdw_by_idx = {}
    for k, pot_key in vdw_coll.key_map.items():
        vdw_by_idx[k.atom_indices[0]] = (pot_key, vdw_coll.potentials[pot_key])

    vdw_scale_14 = float(vdw_coll.scale_14)
    el_scale_14 = float(elec.scale_14)

    atoms: list[QAtom] = []
    for idx, atom in enumerate(molecule.atoms):
        aname = _atom_name(atom.symbol, idx + 1)
        atype = f"{atom.symbol.lower()}{idx + 1}"
        if len(atype) > 8:
            atype = f"{atom.symbol.lower()}{_base36(idx + 1)}"[:8]
        pot_key, pot = vdw_by_idx[idx]
        sigma = float(pot.parameters["sigma"].m_as(off_unit.angstrom))
        eps = float(pot.parameters["epsilon"].m_as(off_unit.kcal / off_unit.mol))
        rmin_half = sigma * (2.0 ** (1.0 / 6.0)) / 2.0
        atoms.append(
            QAtom(
                index=idx,
                name=aname,
                type=atype,
                element=atom.symbol,
                atomic_number=atom.atomic_number,
                charge=float(charges[idx]),
                mass=float(atom.mass.m_as(off_unit.dalton)),
                rmin_half=rmin_half,
                eps=eps,
                eps14=eps * vdw_scale_14,
                sigma=sigma,
                coords=(float(coords[idx, 0]), float(coords[idx, 1]), float(coords[idx, 2])),
                smirks_id=str(getattr(pot_key, "id", "")),
            )
        )

    bonds: list[QBond] = []
    if "Bonds" in interchange.collections:
        bcoll = interchange.collections["Bonds"]
        for k, pot_key in bcoll.key_map.items():
            pot = bcoll.potentials[pot_key]
            bonds.append(
                QBond(
                    atoms=tuple(k.atom_indices),
                    k=float(pot.parameters["k"].m_as(off_unit.kcal / off_unit.mol / off_unit.angstrom**2)),
                    r0=float(pot.parameters["length"].m_as(off_unit.angstrom)),
                    smirks_id=str(getattr(pot_key, "id", "")),
                )
            )

    angles: list[QAngle] = []
    if "Angles" in interchange.collections:
        acoll = interchange.collections["Angles"]
        for k, pot_key in acoll.key_map.items():
            pot = acoll.potentials[pot_key]
            angles.append(
                QAngle(
                    atoms=tuple(k.atom_indices),
                    k=float(pot.parameters["k"].m_as(off_unit.kcal / off_unit.mol / off_unit.radian**2)),
                    theta0=float(pot.parameters["angle"].m_as(off_unit.degree)),
                    smirks_id=str(getattr(pot_key, "id", "")),
                )
            )

    propers: list[QProperTorsion] = []
    if "ProperTorsions" in interchange.collections:
        pcoll = interchange.collections["ProperTorsions"]
        by_quad: dict[tuple[int, int, int, int], list[QProperTerm]] = defaultdict(list)
        for k, pot_key in pcoll.key_map.items():
            pot = pcoll.potentials[pot_key]
            by_quad[tuple(k.atom_indices)].append(
                QProperTerm(
                    k=float(pot.parameters["k"].m_as(off_unit.kcal / off_unit.mol)),
                    periodicity=int(pot.parameters["periodicity"].magnitude),
                    phase=float(pot.parameters["phase"].m_as(off_unit.degree)),
                    idivf=float(pot.parameters["idivf"].magnitude),
                    smirks_id=str(getattr(pot_key, "id", "")),
                )
            )
        for quad, terms in by_quad.items():
            propers.append(QProperTorsion(atoms=quad, terms=tuple(terms)))

    impropers: list[QImproper] = []
    if "ImproperTorsions" in interchange.collections:
        icoll = interchange.collections["ImproperTorsions"]
        for k, pot_key in icoll.key_map.items():
            pot = icoll.potentials[pot_key]
            idivf = float(pot.parameters["idivf"].magnitude)
            impropers.append(
                QImproper(
                    atoms=tuple(k.atom_indices),
                    k=float(pot.parameters["k"].m_as(off_unit.kcal / off_unit.mol)) / idivf,
                    periodicity=int(pot.parameters["periodicity"].magnitude),
                    phase=float(pot.parameters["phase"].m_as(off_unit.degree)),
                    idivf=idivf,
                    smirks_id=str(getattr(pot_key, "id", "")),
                )
            )

    return QParameterSet(
        ligand_name=ligand_name,
        residue_name=residue_name,
        net_charge=net_q,
        atoms=tuple(atoms),
        bonds=tuple(bonds),
        angles=tuple(angles),
        propers=tuple(propers),
        impropers=tuple(impropers),
        options=QOptions(
            scale_14=el_scale_14,
            vdw_scale_14=vdw_scale_14,
            coulomb_constant=332.0637,
        ),
        provenance=QProvenance(offxml=offxml_name),
    )


__all__ = [
    "DEFAULT_BONDED_ABS_TOL",
    "DEFAULT_BONDED_REL_TOL",
    "DEFAULT_FORCE_ABS_TOL",
    "DEFAULT_NONBONDED_ABS_FLOOR",
    "DEFAULT_NONBONDED_REL_TOL",
    "EN_FIELDS",
    "EnergyParityReport",
    "OpenMMReferenceResult",
    "QTopAngle",
    "QTopAtomType",
    "QTopBond",
    "QTopImproper",
    "QTopology",
    "QTopTorsion",
    "QVacuumResult",
    "TermDiff",
    "TopologyComparison",
    "build_qparameter_set_from_interchange",
    "compare_q_vs_openmm",
    "compare_topology",
    "evaluate_openmm_reference",
    "evaluate_qparameter_set_parity",
    "find_q_binary",
    "read_en_records",
    "read_q_restart",
    "read_q_topology",
    "run_q_vacuum",
    "write_pdb_from_qparams",
    "write_q_files_from_param_set",
    "write_q_restart",
]
