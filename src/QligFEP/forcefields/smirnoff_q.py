"""Intermediate parameter representation and SMIRNOFF-to-Q converter (v2).

Defines ``QParameterSet`` and its immutable component dataclasses representing
Q force-field parameters extracted from an OpenFF ``Interchange`` without
lossy string parsing or legacy truncation, together with builders and Q
``.lib`` / ``.prm`` / ``.pdb`` writers.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Literal, TextIO

import numpy as np

from ..provenance import provenance_header

ALLOWED_INTERCHANGE_COLLECTIONS: frozenset[str] = frozenset(
    {
        "Constraints",
        "Bonds",
        "Angles",
        "ProperTorsions",
        "ImproperTorsions",
        "vdW",
        "Electrostatics",
    }
)

DEFAULT_COULOMB_CONSTANT = 332.0637
_RMIN_HALF_FROM_SIGMA = 2.0 ** (-5.0 / 6.0)
_BASE36_ALPHABET = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"


@dataclass(frozen=True)
class QAtom:
    """Single atom entry in Q parameter representation.

    Attributes:
        index: Zero-based atom index in the molecule/topology.
        name: Q atom name (at most 4 characters, e.g. ``C1``, ``ClA0``).
        type: Q atom type name (at most 8 characters, e.g. ``c1``, ``Xc1``).
        element: Element symbol (e.g. ``C``, ``Cl``).
        atomic_number: Atomic number (e.g. ``6``, ``17``).
        charge: Partial charge in elementary charge units (IEEE-754 float64).
        mass: Atomic mass in Da (g/mol).
        rmin_half: Lennard-Jones R* / 2 in Angstrom (``sigma * 2**(-5/6)``).
        eps: Lennard-Jones well depth epsilon in kcal/mol.
        eps14: 1-4 scaled Lennard-Jones epsilon in kcal/mol (``eps * vdw_scale_14``).
        sigma: Lennard-Jones sigma in Angstrom (optional; 0.0 if unspecified).
        coords: Cartesian coordinates (x, y, z) in Angstrom.
        smirks_id: vdW SMIRKS parameter ID from Interchange (for provenance/typing).
        charge_smirks_id: Charge parameter/handler ID from Interchange.
    """

    index: int
    name: str
    type: str
    element: str
    atomic_number: int
    charge: float
    mass: float
    rmin_half: float
    eps: float
    eps14: float
    sigma: float = 0.0
    coords: tuple[float, float, float] = (0.0, 0.0, 0.0)
    smirks_id: str = ""
    charge_smirks_id: str = ""

    def __post_init__(self) -> None:
        if self.index < 0:
            raise ValueError(f"Atom index must be >= 0, got {self.index}")
        if not self.name or len(self.name) > 4:
            raise ValueError(f"Atom name {self.name!r} exceeds Q's 4-character limit")
        if not self.type or len(self.type) > 8:
            raise ValueError(f"Atom type {self.type!r} exceeds Q's 8-character limit")
        if self.rmin_half < 0.0 or self.eps < 0.0 or self.eps14 < 0.0:
            raise ValueError(
                f"Atom {self.name!r} has negative vdW parameter: "
                f"rmin_half={self.rmin_half}, eps={self.eps}, eps14={self.eps14}"
            )
        if len(self.coords) != 3:
            raise ValueError(f"Atom {self.name!r} coords must have length 3, got {len(self.coords)}")
        object.__setattr__(self, "charge", float(self.charge))


@dataclass(frozen=True)
class QBond:
    """Harmonic bond parameter in Q's ``E = 0.5 * k * (r - r0)**2`` convention."""

    atoms: tuple[int, int]
    k: float
    r0: float
    smirks_id: str = ""
    constrained: bool = False

    def __post_init__(self) -> None:
        if len(self.atoms) != 2:
            raise ValueError(f"Bond must reference 2 atoms, got {self.atoms!r}")


@dataclass(frozen=True)
class QAngle:
    """Harmonic angle parameter in Q's ``E = 0.5 * k * (theta - theta0)**2`` convention."""

    atoms: tuple[int, int, int]
    k: float
    theta0: float
    smirks_id: str = ""

    def __post_init__(self) -> None:
        if len(self.atoms) != 3:
            raise ValueError(f"Angle must reference 3 atoms, got {self.atoms!r}")


@dataclass(frozen=True)
class QProperTerm:
    """Single Fourier term of a proper torsion in Q's ``k/idivf * (1 + cos(n*phi - phase))`` convention."""

    k: float
    periodicity: int
    phase: float
    idivf: float = 1.0
    smirks_id: str = ""

    def __post_init__(self) -> None:
        if self.periodicity < 1:
            raise ValueError(f"Proper torsion periodicity must be >= 1, got {self.periodicity}")
        if self.idivf <= 0.0:
            raise ValueError(f"Proper torsion idivf must be > 0, got {self.idivf}")


@dataclass(frozen=True)
class QProperTorsion:
    """Ordered multi-term proper torsion for an atom quartet ``(i, j, k, l)``."""

    atoms: tuple[int, int, int, int]
    terms: tuple[QProperTerm, ...]

    def __post_init__(self) -> None:
        if len(self.atoms) != 4:
            raise ValueError(f"Proper torsion must reference 4 atoms, got {self.atoms!r}")
        if not self.terms:
            raise ValueError(f"Proper torsion {self.atoms!r} must have at least one term")


@dataclass(frozen=True)
class QImproper:
    """Single trefoil-expanded periodic improper torsion in OpenMM ``(central, a, b, c)`` order.

    ``k`` is already divided by ``idivf`` (i.e. ``k_xml / 3``) because Q's
    ``improper2`` potential does not take an ``idivf`` column. Negative ``k``
    values (e.g. OpenFF ``i5``) are valid and preserved.
    """

    atoms: tuple[int, int, int, int]
    k: float
    periodicity: int = 2
    phase: float = 180.0
    idivf: float = 3.0
    smirks_id: str = ""

    def __post_init__(self) -> None:
        if len(self.atoms) != 4:
            raise ValueError(f"Improper torsion must reference 4 atoms, got {self.atoms!r}")
        if self.periodicity != 2:
            raise ValueError(
                f"Q periodic improper potential requires periodicity == 2, got {self.periodicity}"
            )
        if self.idivf <= 0.0:
            raise ValueError(f"Improper idivf must be > 0, got {self.idivf}")


@dataclass(frozen=True)
class QOptions:
    """``[options]`` header settings for Q ``.prm`` files."""

    name: str = "Q-OpenFF"
    ff_type: str = "AMBER"
    vdw_rule: Literal["arithmetic", "geometric"] = "arithmetic"
    scale_14: float = 0.833333
    vdw_scale_14: float = 0.5
    coulomb_constant: float = DEFAULT_COULOMB_CONSTANT
    switch_atoms: bool = False
    improper_potential: str = "periodic"
    improper_definition: str = "explicit"

    def __post_init__(self) -> None:
        if self.vdw_rule not in ("arithmetic", "geometric"):
            raise ValueError(f"Unsupported vdw_rule {self.vdw_rule!r}")
        if self.coulomb_constant <= 0.0:
            raise ValueError(f"coulomb_constant must be > 0, got {self.coulomb_constant}")


@dataclass(frozen=True)
class QProvenance:
    """Provenance metadata for a SMIRNOFF-derived ``QParameterSet``."""

    offxml: str
    offxml_sha256: str = ""
    charge_method: str = "offxml"
    charge_model: str | None = None
    openff_toolkit_version: str = ""
    openff_interchange_version: str = ""
    openff_nagl_version: str = ""
    qparams_version: str = "2.0"


@dataclass(frozen=True)
class QParameterSet:
    """Complete intermediate parameter set for one ligand/residue ready for Q ``.lib``/``.prm`` writing."""

    ligand_name: str
    residue_name: str = "LIG"
    net_charge: int = 0
    atoms: tuple[QAtom, ...] = ()
    bonds: tuple[QBond, ...] = ()
    angles: tuple[QAngle, ...] = ()
    propers: tuple[QProperTorsion, ...] = ()
    impropers: tuple[QImproper, ...] = ()
    options: QOptions = field(default_factory=QOptions)
    provenance: QProvenance = field(default_factory=lambda: QProvenance(offxml=""))

    def __post_init__(self) -> None:
        n_atoms = len(self.atoms)
        seen_names: set[str] = set()
        for expected_idx, atom in enumerate(self.atoms):
            if atom.index != expected_idx:
                raise ValueError(
                    f"Ligand {self.ligand_name!r}: atom indices must be sequential 0..N-1, "
                    f"expected {expected_idx}, got {atom.index}"
                )
            if atom.name in seen_names:
                raise ValueError(f"Ligand {self.ligand_name!r}: duplicate atom name {atom.name!r}")
            seen_names.add(atom.name)

        if n_atoms > 0:
            charge_sum = sum(atom.charge for atom in self.atoms)
            if abs(charge_sum - self.net_charge) > 1e-4:
                raise ValueError(
                    f"Ligand {self.ligand_name!r}: atomic charges sum to {charge_sum:.6f}, "
                    f"which does not match integer net_charge={self.net_charge}"
                )

        def _check_indices(label: str, indices: tuple[int, ...]) -> None:
            for idx in indices:
                if not (0 <= idx < n_atoms):
                    raise ValueError(
                        f"Ligand {self.ligand_name!r}: {label} references atom index {idx} "
                        f"out of range [0, {n_atoms})"
                    )

        for bond in self.bonds:
            _check_indices("bond", bond.atoms)
        for angle in self.angles:
            _check_indices("angle", angle.atoms)
        for proper in self.propers:
            _check_indices("proper torsion", proper.atoms)
        for improper in self.impropers:
            _check_indices("improper torsion", improper.atoms)

    def with_type_prefix(self, prefix: str | None) -> QParameterSet:
        """Return a copy with ``prefix`` prepended to every atom's Q type name."""
        if not prefix:
            return self
        prefixed_atoms = tuple(replace(atom, type=f"{prefix}{atom.type}") for atom in self.atoms)
        return replace(self, atoms=prefixed_atoms)

    def rounded_charges(self, decimals: int = 6) -> np.ndarray:
        """Return atomic charges rounded to ``decimals`` while preserving integer net charge."""
        if not self.atoms:
            return np.zeros(0, dtype=np.float64)
        raw = np.array([atom.charge for atom in self.atoms], dtype=np.float64)
        return round_charges_preserving_sum(raw, decimals=decimals)


def round_charges_preserving_sum(charges: np.ndarray, decimals: int = 6) -> np.ndarray:
    """Round atomic charges while retaining the molecule's integer net charge.

    Uses largest-remainder rounding so every returned charge is representable at
    ``decimals`` decimal places and their sum equals the integer nearest to the
    unrounded sum.
    """
    charges = np.asarray(charges, dtype=np.float64)
    if charges.ndim != 1 or charges.size == 0 or not np.all(np.isfinite(charges)):
        raise ValueError("charges must be a non-empty, finite one-dimensional array")

    raw_sum = float(charges.sum())
    target_charge = round(raw_sum)
    if not np.isclose(raw_sum, target_charge, atol=1e-4):
        raise ValueError(f"Partial charges sum to {raw_sum:.10f}, not an integer net charge")

    # Remove tiny sub-ulp/float32 residual uniformly before scaling so
    # floor-remainder counting stays strictly within [0, charges.size].
    adjusted = charges + (target_charge - raw_sum) / charges.size
    scale = 10**decimals
    scaled = adjusted * scale
    rounded_units = np.floor(scaled).astype(np.int64)
    units_to_add = target_charge * scale - int(rounded_units.sum())
    if not 0 <= units_to_add <= charges.size:
        raise ValueError("Could not preserve the net charge at the requested precision")

    order = np.argsort(-(scaled - rounded_units), kind="stable")
    rounded_units[order[:units_to_add]] += 1
    return rounded_units.astype(np.float64) / scale


def _encode_base36(value: int, width: int) -> str:
    """Encode a non-negative integer as uppercase base-36 zero-padded to ``width``."""
    if value < 0:
        raise ValueError(f"Base-36 value must be non-negative, got {value}")
    digits: list[str] = []
    n = value
    while n > 0:
        digits.append(_BASE36_ALPHABET[n % 36])
        n //= 36
    encoded = "".join(reversed(digits)) or "0"
    if len(encoded) > width:
        raise ValueError(f"Value {value} overflows {width}-character base-36 field")
    return encoded.rjust(width, "0")


def format_atom_name(element: str, atom_number_1based: int) -> str:
    """Generate a unique Q atom name (<= 4 chars) from element symbol and 1-based atom index.

    Uses ``<element><index>`` when it fits in 4 characters (all 1-letter elements up to
    999 and 2-letter elements up to 99). For larger indices (e.g. 2-letter elements beyond
    atom 99), falls back to a collision-free uppercase base-36 suffix starting with ``A``
    (e.g. ``ClA0`` for atom 100, ``ClA1`` for atom 101, ..., ``ClZZ`` for atom 1035).
    """
    if atom_number_1based < 1:
        raise ValueError(f"1-based atom index must be >= 1, got {atom_number_1based}")
    if not element or len(element) > 2:
        raise ValueError(f"Element symbol {element!r} cannot fit in Q's 4-character atom name")

    candidate = f"{element}{atom_number_1based}"
    if len(candidate) <= 4:
        return candidate

    if len(element) == 2:
        offset = atom_number_1based - 100
        # Start at 10*36 = 360 ("A0") so suffixes never begin with a digit 0-9
        # and cannot collide with decimal names Cl1..Cl99.
        code_int = 10 * 36 + offset
        if code_int >= 36 * 36:
            raise ValueError(
                f"Atom index {atom_number_1based} for 2-letter element {element!r} exceeds Q 4-char capacity (max 1035)"
            )
        return f"{element}{_encode_base36(code_int, 2)}"

    # 1-letter element > 999: start at 10*36^2 = 12960 ("A00") -> covers up to atom 34695
    offset = atom_number_1based - 1000
    code_int = 10 * 36 * 36 + offset
    if code_int >= 36**3:
        raise ValueError(
            f"Atom index {atom_number_1based} for element {element!r} exceeds Q 4-char capacity"
        )
    return f"{element}{_encode_base36(code_int, 3)}"


def _resolve_offxml_sha256(forcefield_spec: str, ff_obj: Any) -> str:
    """Return SHA-256 hex digest for ``forcefield_spec`` (file on disk, bundled offxml, or XML fallback)."""
    direct = Path(forcefield_spec)
    if direct.is_file():
        return hashlib.sha256(direct.read_bytes()).hexdigest()

    try:
        from openff.toolkit.typing.engines.smirnoff.forcefield import _get_force_field_paths

        for dir_path in _get_force_field_paths():
            candidate = Path(dir_path) / forcefield_spec
            if candidate.is_file():
                return hashlib.sha256(candidate.read_bytes()).hexdigest()
    except Exception:
        pass

    try:
        import openforcefields

        candidate = Path(openforcefields.__file__).resolve().parent / "offxml" / forcefield_spec
        if candidate.is_file():
            return hashlib.sha256(candidate.read_bytes()).hexdigest()
    except Exception:
        pass

    return hashlib.sha256(ff_obj.to_string().encode("utf-8")).hexdigest()


def _package_version(dist_or_mod: str) -> str:
    """Best-effort version lookup without failing if metadata is absent."""
    try:
        import importlib

        mod = importlib.import_module(dist_or_mod)
        ver = getattr(mod, "__version__", "")
        if ver:
            return str(ver)
    except Exception:
        pass
    try:
        from importlib.metadata import version

        return version(dist_or_mod.replace(".", "-"))
    except Exception:
        return ""


def build_q_parameter_set(
    molecule: Any,
    forcefield: str | Any = "openff-2.3.0.offxml",
    *,
    forcefield_name: str | None = None,
    ligand_name: str | None = None,
    residue_name: str = "LIG",
    prefix: str | None = None,
    charge_method: str = "offxml",
    coulomb_constant: float = DEFAULT_COULOMB_CONSTANT,
) -> QParameterSet:
    """Parameterize an OpenFF ``Molecule`` via ``Interchange.from_smirnoff`` into a ``QParameterSet``.

    Args:
        molecule: OpenFF ``Molecule`` instance (must have integer net formal charge).
        forcefield: Force-field name/path (e.g. ``"openff-2.3.0.offxml"``) or an
            already-instantiated ``openff.toolkit.ForceField``.
        forcefield_name: Optional original offxml name/path used for provenance when
            ``forcefield`` is an already-instantiated ``ForceField``.
        ligand_name: Name for error messages and provenance; defaults to ``molecule.name``.
        residue_name: Residue name for ``.lib`` output (default ``"LIG"``).
        prefix: Optional atom type prefix (e.g. ``"X"``, ``"Q"``).
        charge_method: ``"offxml"`` (default, uses the offxml's own charge handler),
            ``"am1bcc"`` (explicit AmberTools/OpenFF AM1-BCC override via
            ``charge_from_molecules``), or an explicit NAGL model name/path.
        coulomb_constant: Q electrostatic Coulomb constant (default ``332.0637``).
    """
    from openff.interchange import Interchange
    from openff.toolkit import ForceField, Molecule, Topology
    from openff.units import unit

    if not isinstance(molecule, Molecule):
        raise TypeError(f"Expected openff.toolkit.Molecule, got {type(molecule).__name__}")

    lname = ligand_name or molecule.name or "LIG"
    if hasattr(molecule, "virtual_sites") and len(molecule.virtual_sites) > 0:
        raise ValueError(f"Ligand {lname!r} contains virtual sites, which are unsupported by Q")

    if isinstance(forcefield, ForceField):
        ff_obj = forcefield
        ff_name = forcefield_name or str(getattr(ff_obj, "_name", "") or "custom.offxml")
    else:
        ff_name = forcefield_name or str(forcefield)
        ff_obj = ForceField(str(forcefield))

    if "VirtualSites" in ff_obj.registered_parameter_handlers:
        vs_handler = ff_obj.get_parameter_handler("VirtualSites")
        if getattr(vs_handler, "parameters", []):
            raise ValueError(f"Force field {ff_name!r} defines VirtualSites, which are unsupported by Q")

    # Validate integer net charge on input molecule before building Interchange
    raw_formal = float(molecule.total_charge.m_as(unit.elementary_charge))
    net_charge = round(raw_formal)
    if not math.isclose(raw_formal, net_charge, abs_tol=1e-6):
        raise ValueError(f"Ligand {lname!r} has non-integer formal charge {raw_formal}")

    mol_copy = Molecule(molecule)
    topology = Topology.from_molecules([mol_copy])

    charge_model_used: str | None = None
    if charge_method == "offxml":
        try:
            interchange = Interchange.from_smirnoff(ff_obj, topology)
        except Exception as exc:
            raise ValueError(
                f"Failed to assign charges for ligand {lname!r} using {ff_name!r} default charge handler: {exc}"
            ) from exc
    elif charge_method == "am1bcc":
        try:
            mol_copy.assign_partial_charges(partial_charge_method="am1bcc")
            interchange = Interchange.from_smirnoff(
                ff_obj, topology, charge_from_molecules=[mol_copy]
            )
            charge_model_used = "am1bcc"
        except Exception as exc:
            raise ValueError(
                f"Failed to assign AM1-BCC charges for ligand {lname!r}: {exc}"
            ) from exc
    else:
        # Explicit NAGL model override
        from openff.toolkit.utils.nagl_wrapper import NAGLToolkitWrapper

        try:
            nagl_wrapper = NAGLToolkitWrapper()
            nagl_wrapper.assign_partial_charges(mol_copy, partial_charge_method=charge_method)
            interchange = Interchange.from_smirnoff(
                ff_obj, topology, charge_from_molecules=[mol_copy]
            )
            charge_model_used = charge_method
        except Exception as exc:
            raise ValueError(
                f"Failed to assign charges for ligand {lname!r} with NAGL model {charge_method!r}: {exc}"
            ) from exc

    return from_interchange(
        interchange,
        molecule=mol_copy,
        ligand_name=lname,
        residue_name=residue_name,
        prefix=prefix,
        offxml=ff_name,
        offxml_sha256=_resolve_offxml_sha256(ff_name, ff_obj),
        charge_method=charge_method,
        charge_model=charge_model_used,
        coulomb_constant=coulomb_constant,
    )


def from_interchange(
    interchange: Any,
    *,
    molecule: Any | None = None,
    ligand_name: str = "LIG",
    residue_name: str = "LIG",
    prefix: str | None = None,
    offxml: str = "",
    offxml_sha256: str = "",
    charge_method: str = "offxml",
    charge_model: str | None = None,
    coulomb_constant: float = DEFAULT_COULOMB_CONSTANT,
) -> QParameterSet:
    """Extract a ``QParameterSet`` directly from an OpenFF ``Interchange``."""
    from openff.units import unit

    collections = interchange.collections
    unsupported = sorted(set(collections.keys()) - ALLOWED_INTERCHANGE_COLLECTIONS)
    if unsupported:
        raise ValueError(
            f"Ligand {ligand_name!r}: unsupported Interchange collection(s): {unsupported}"
        )

    if "vdW" not in collections or "Electrostatics" not in collections:
        raise ValueError(
            f"Ligand {ligand_name!r}: Interchange must contain both 'vdW' and 'Electrostatics'"
        )

    topology = interchange.topology
    if molecule is None:
        mols = list(topology.molecules)
        if len(mols) != 1:
            raise ValueError(
                f"Ligand {ligand_name!r}: expected single-molecule topology, got {len(mols)}"
            )
        molecule = mols[0]

    if hasattr(molecule, "virtual_sites") and len(molecule.virtual_sites) > 0:
        raise ValueError(f"Ligand {ligand_name!r} contains virtual sites, which are unsupported by Q")

    vdw_col = collections["vdW"]
    elec_col = collections["Electrostatics"]

    mixing_rule = str(getattr(vdw_col, "mixing_rule", "")).lower()
    if mixing_rule != "lorentz-berthelot":
        raise ValueError(
            f"Ligand {ligand_name!r}: unsupported vdW combining rule {mixing_rule!r} "
            "(expected 'lorentz-berthelot')"
        )
    vdw_expr = str(getattr(vdw_col, "expression", ""))
    if vdw_expr and "12" not in vdw_expr and "sigma" not in vdw_expr:
        raise ValueError(
            f"Ligand {ligand_name!r}: unsupported vdW potential expression {vdw_expr!r}"
        )
    if getattr(vdw_col, "pair_potentials", None):
        raise ValueError(f"Ligand {ligand_name!r}: vdW pair overrides (NBFIX) are unsupported")

    vdw_scale_14 = float(vdw_col.scale_14)
    el_scale_14 = float(elec_col.scale_14)

    # Coordinates (Angstrom)
    n_atoms = molecule.n_atoms
    if molecule.n_conformers > 0 and molecule.conformers[0] is not None:
        coords_arr = np.asarray(molecule.conformers[0].m_as(unit.angstrom), dtype=np.float64)
        if coords_arr.shape != (n_atoms, 3):
            raise ValueError(
                f"Ligand {ligand_name!r}: expected conformer shape ({n_atoms}, 3), got {coords_arr.shape}"
            )
    else:
        coords_arr = np.zeros((n_atoms, 3), dtype=np.float64)

    # Per-atom charges (float64) & SMIRKS metadata
    charges_by_idx: dict[int, float] = {}
    for top_key, q_val in elec_col.charges.items():
        if len(top_key.atom_indices) != 1:
            raise ValueError(
                f"Ligand {ligand_name!r}: non-atomic charge key {top_key!r} (virtual site?)"
            )
        charges_by_idx[top_key.atom_indices[0]] = float(q_val.m_as(unit.elementary_charge))

    charge_smirks_by_idx: dict[int, str] = {}
    inferred_charge_model = charge_model
    for top_key, pot_key in elec_col.key_map.items():
        idx = getattr(top_key, "this_atom_index", None)
        if idx is None and hasattr(top_key, "atom_indices"):
            idx = top_key.atom_indices[0]
        if idx is not None:
            charge_smirks_by_idx[idx] = str(pot_key.id)
        if inferred_charge_model is None and hasattr(top_key, "extras"):
            extras = top_key.extras or {}
            inferred_charge_model = extras.get("partial_charge_method") or extras.get("handler")

    # Per-atom vdW
    vdw_by_idx: dict[int, tuple[float, float, str]] = {}
    for top_key, pot_key in vdw_col.key_map.items():
        if len(top_key.atom_indices) != 1:
            raise ValueError(
                f"Ligand {ligand_name!r}: non-atomic vdW key {top_key!r} (virtual site?)"
            )
        params = vdw_col.potentials[pot_key].parameters
        sigma = float(params["sigma"].m_as(unit.angstrom))
        eps = float(params["epsilon"].m_as(unit.kilocalorie_per_mole))
        vdw_by_idx[top_key.atom_indices[0]] = (sigma, eps, str(pot_key.id))

    if len(charges_by_idx) != n_atoms or len(vdw_by_idx) != n_atoms:
        raise ValueError(
            f"Ligand {ligand_name!r}: incomplete nonbonded parameters "
            f"(atoms={n_atoms}, charges={len(charges_by_idx)}, vdw={len(vdw_by_idx)})"
        )

    raw_charge_sum = sum(charges_by_idx[i] for i in range(n_atoms))
    net_charge = round(raw_charge_sum)
    if not math.isclose(raw_charge_sum, net_charge, abs_tol=1e-4):
        raise ValueError(
            f"Ligand {ligand_name!r}: non-integer net charge {raw_charge_sum:.8f}"
        )

    atoms: list[QAtom] = []
    for idx in range(n_atoms):
        off_atom = molecule.atoms[idx]
        elem = off_atom.symbol
        name = format_atom_name(elem, idx + 1)
        atom_type = f"{prefix or ''}{name.lower()}"
        sigma, eps, vdw_id = vdw_by_idx[idx]
        rmin_half = sigma * _RMIN_HALF_FROM_SIGMA
        eps14 = eps * vdw_scale_14
        mass = float(off_atom.mass.m_as(unit.dalton))
        c = coords_arr[idx]
        atoms.append(
            QAtom(
                index=idx,
                name=name,
                type=atom_type,
                element=elem,
                atomic_number=int(off_atom.atomic_number),
                charge=charges_by_idx[idx],
                mass=mass,
                rmin_half=rmin_half,
                eps=eps,
                eps14=eps14,
                sigma=sigma,
                coords=(float(c[0]), float(c[1]), float(c[2])),
                smirks_id=vdw_id,
                charge_smirks_id=charge_smirks_by_idx.get(idx, ""),
            )
        )

    # Constraints (track constrained bond pairs; every constrained bond must also have a Bond entry)
    constrained_pairs: set[tuple[int, int]] = set()
    if "Constraints" in collections:
        for top_key in collections["Constraints"].key_map:
            i, j = top_key.atom_indices
            constrained_pairs.add((min(i, j), max(i, j)))

    # Bonds
    bonds: list[QBond] = []
    bond_pairs: set[tuple[int, int]] = set()
    if "Bonds" in collections:
        bonds_col = collections["Bonds"]
        for top_key, pot_key in bonds_col.key_map.items():
            i, j = top_key.atom_indices
            params = bonds_col.potentials[pot_key].parameters
            k = float(params["k"].m_as(unit.kilocalorie_per_mole / unit.angstrom**2))
            r0 = float(params["length"].m_as(unit.angstrom))
            pair = (min(i, j), max(i, j))
            bond_pairs.add(pair)
            bonds.append(
                QBond(
                    atoms=(i, j),
                    k=k,
                    r0=r0,
                    smirks_id=str(pot_key.id),
                    constrained=(pair in constrained_pairs),
                )
            )
    missing_constraints = constrained_pairs - bond_pairs
    if missing_constraints:
        raise ValueError(
            f"Ligand {ligand_name!r}: constraint(s) {sorted(missing_constraints)} have no Bonds entry"
        )

    # Angles
    angles: list[QAngle] = []
    if "Angles" in collections:
        angles_col = collections["Angles"]
        for top_key, pot_key in angles_col.key_map.items():
            i, j, k_idx = top_key.atom_indices
            params = angles_col.potentials[pot_key].parameters
            k = float(params["k"].m_as(unit.kilocalorie_per_mole / unit.radian**2))
            theta0 = float(params["angle"].m_as(unit.degree))
            angles.append(
                QAngle(
                    atoms=(i, j, k_idx),
                    k=k,
                    theta0=theta0,
                    smirks_id=str(pot_key.id),
                )
            )

    # ProperTorsions: group terms by atom quartet, ordered by mult
    propers: list[QProperTorsion] = []
    if "ProperTorsions" in collections:
        prop_col = collections["ProperTorsions"]
        grouped: dict[tuple[int, int, int, int], list[tuple[int, QProperTerm]]] = {}
        for top_key, pot_key in prop_col.key_map.items():
            quartet = tuple(int(a) for a in top_key.atom_indices)
            if len(quartet) != 4:
                raise ValueError(f"Ligand {ligand_name!r}: invalid proper torsion key {quartet!r}")
            mult_idx = int(getattr(top_key, "mult", 0) or 0)
            params = prop_col.potentials[pot_key].parameters
            k = float(params["k"].m_as(unit.kilocalorie_per_mole))
            periodicity = int(round(float(params["periodicity"].m_as(unit.dimensionless))))
            phase = float(params["phase"].m_as(unit.degree))
            idivf = float(params["idivf"].m_as(unit.dimensionless))
            term = QProperTerm(
                k=k,
                periodicity=periodicity,
                phase=phase,
                idivf=idivf,
                smirks_id=str(pot_key.id),
            )
            grouped.setdefault(quartet, []).append((mult_idx, term))  # type: ignore[arg-type]

        for quartet, indexed_terms in grouped.items():
            indexed_terms.sort(key=lambda item: item[0])
            propers.append(
                QProperTorsion(
                    atoms=quartet,
                    terms=tuple(term for _, term in indexed_terms),
                )
            )

    # ImproperTorsions: already trefoil-expanded in Interchange in OpenMM (central, a, b, c) order
    impropers: list[QImproper] = []
    if "ImproperTorsions" in collections:
        imp_col = collections["ImproperTorsions"]
        for top_key, pot_key in imp_col.key_map.items():
            quartet = tuple(int(a) for a in top_key.atom_indices)
            if len(quartet) != 4:
                raise ValueError(f"Ligand {ligand_name!r}: invalid improper torsion key {quartet!r}")
            params = imp_col.potentials[pot_key].parameters
            k_raw = float(params["k"].m_as(unit.kilocalorie_per_mole))
            periodicity = int(round(float(params["periodicity"].m_as(unit.dimensionless))))
            if periodicity != 2:
                raise ValueError(
                    f"Ligand {ligand_name!r}: improper {quartet} ({pot_key.id}) has "
                    f"periodicity={periodicity}, expected 2 for Q periodic improper"
                )
            phase = float(params["phase"].m_as(unit.degree))
            idivf = float(params["idivf"].m_as(unit.dimensionless))
            impropers.append(
                QImproper(
                    atoms=quartet,  # type: ignore[arg-type]
                    k=k_raw / idivf,
                    periodicity=periodicity,
                    phase=phase,
                    idivf=idivf,
                    smirks_id=str(pot_key.id),
                )
            )

    options = QOptions(
        name="Q-OpenFF",
        ff_type="AMBER",
        vdw_rule="arithmetic",
        scale_14=el_scale_14,
        vdw_scale_14=vdw_scale_14,
        coulomb_constant=coulomb_constant,
        switch_atoms=False,
        improper_potential="periodic",
        improper_definition="explicit",
    )
    provenance = QProvenance(
        offxml=offxml,
        offxml_sha256=offxml_sha256,
        charge_method=charge_method,
        charge_model=inferred_charge_model,
        openff_toolkit_version=_package_version("openff.toolkit"),
        openff_interchange_version=_package_version("openff.interchange"),
        openff_nagl_version=_package_version("openff.nagl"),
    )

    return QParameterSet(
        ligand_name=ligand_name,
        residue_name=residue_name,
        net_charge=net_charge,
        atoms=tuple(atoms),
        bonds=tuple(bonds),
        angles=tuple(angles),
        propers=tuple(propers),
        impropers=tuple(impropers),
        options=options,
        provenance=provenance,
    )


def _provenance_details(param_set: QParameterSet, generator: str, **extra: object) -> str:
    """Build a Q provenance header block including OpenFF versions and offxml SHA-256."""
    prov = param_set.provenance
    details: dict[str, object] = {
        "Ligand": param_set.ligand_name,
        "Force field": prov.offxml or "custom",
    }
    if prov.offxml_sha256:
        details["OFFXML sha256"] = prov.offxml_sha256
    charge_desc = prov.charge_method
    if prov.charge_model and prov.charge_model != prov.charge_method:
        charge_desc = f"{prov.charge_method} ({prov.charge_model})"
    details["Charges"] = charge_desc
    versions = []
    if prov.openff_toolkit_version:
        versions.append(f"toolkit={prov.openff_toolkit_version}")
    if prov.openff_interchange_version:
        versions.append(f"interchange={prov.openff_interchange_version}")
    if prov.openff_nagl_version:
        versions.append(f"nagl={prov.openff_nagl_version}")
    if versions:
        details["OpenFF"] = ", ".join(versions)
    details.update(extra)
    return provenance_header(generator, details=details)


def _fmt_charge(val: float, decimals: int = 6) -> str:
    """Format atomic charge at ``decimals`` precision without ``-0.000000``."""
    if abs(val) < 0.5 * (10.0 ** (-decimals)):
        val = 0.0
    return f"{val:.{decimals}f}"


def _fmt_eps(val: float) -> str:
    """Format LJ epsilon with >= 6 significant digits (8 significant digits, preserving polar H ~1e-5)."""
    if val == 0.0:
        return "0.000000"
    return f"{val:.8g}"


def format_lib(
    param_set: QParameterSet,
    *,
    prefix: str | None = None,
    residue_name: str | None = None,
    include_provenance: bool = True,
    generator: str = "QligFEP.forcefields.smirnoff_q.write_lib",
) -> str:
    """Serialize ``param_set`` to Q ``.lib`` text (6-decimal sum-preserving charges, trefoil impropers)."""
    ps = param_set.with_type_prefix(prefix)
    res_name = residue_name or ps.residue_name
    rounded_q = ps.rounded_charges(decimals=6)
    total_q_str = _fmt_charge(float(rounded_q.sum()), decimals=6)

    lines: list[str] = []
    if include_provenance:
        lines.append(_provenance_details(ps, generator, Residue=res_name).rstrip("\n"))

    lines.append(f"{{{res_name}}}    ! atoms no {len(ps.atoms)}   total charge {total_q_str} ")
    lines.append("")
    lines.append("[info] ")
    lines.append(" SYBYLtype RESIDUE ")
    lines.append("")
    lines.append("[atoms] ")
    for atom, q in zip(ps.atoms, rounded_q):
        q_str = _fmt_charge(float(q), decimals=6)
        lines.append(f"{atom.index + 1:>4d}   {atom.name:<10s}{atom.type:<11s}{q_str:>12s}")

    lines.append("")
    lines.append("[bonds]")
    for bond in ps.bonds:
        ai = ps.atoms[bond.atoms[0]].name
        aj = ps.atoms[bond.atoms[1]].name
        lines.append(f"{ai:<10s}{aj}")

    lines.append("")
    lines.append("[impropers]")
    for imp in ps.impropers:
        ai = ps.atoms[imp.atoms[0]].name
        aj = ps.atoms[imp.atoms[1]].name
        ak = ps.atoms[imp.atoms[2]].name
        al = ps.atoms[imp.atoms[3]].name
        lines.append(f"{ai:<10s}{aj:<10s}{ak:<10s}{al}")

    return "\n".join(lines) + "\n"


def format_prm(
    param_set: QParameterSet,
    *,
    prefix: str | None = None,
    include_provenance: bool = True,
    include_options: bool = True,
    generator: str = "QligFEP.forcefields.smirnoff_q.write_prm",
) -> str:
    """Serialize ``param_set`` to Q ``.prm`` text with full v2 precision and ligand markers."""
    ps = param_set.with_type_prefix(prefix)
    opts = ps.options
    lines: list[str] = []

    if include_provenance:
        lines.append(_provenance_details(ps, generator).rstrip("\n"))

    lines.append("[options]")
    if include_options:
        lines.append(f"{'name':<31s}{opts.name}")
        lines.append(f"{'type':<31s}{opts.ff_type}")
        lines.append(f"{'vdw_rule':<31s}{opts.vdw_rule}")
        lines.append(f"{'scale_14':<31s}{opts.scale_14:.6f}")
        lines.append(f"{'switch_atoms':<31s}{'on' if opts.switch_atoms else 'off'}")
        lines.append(f"{'improper_potential':<31s}{opts.improper_potential}")
        lines.append(f"{'improper_definition':<31s}{opts.improper_definition}")
        lines.append(f"{'coulomb_constant':<31s}{opts.coulomb_constant:.4f}")
    lines.append("")

    # [atom_types]
    lines.append("[atom_types]")
    lines.append("! Ligand vdW parameters")
    seen_types: dict[str, tuple[float, float, float, float]] = {}
    for atom in ps.atoms:
        sig = (atom.rmin_half, atom.eps, atom.eps14, atom.mass)
        if atom.type in seen_types:
            if seen_types[atom.type] != sig:
                raise ValueError(
                    f"Ligand {ps.ligand_name!r}: conflicting vdW parameters for atom type {atom.type!r}"
                )
            continue
        seen_types[atom.type] = sig
        eps_s = _fmt_eps(atom.eps)
        eps14_s = _fmt_eps(atom.eps14)
        lines.append(
            f"{atom.type:<10s}{atom.rmin_half:>12.6f}{0.0:>8.1f}{eps_s:>15s}"
            f"{atom.rmin_half:>12.6f}{eps14_s:>15s}{atom.mass:>11.4f}"
        )
    lines.append("! End ligand vdW parameters")
    lines.append("")

    # [bonds]
    lines.append("[bonds]")
    lines.append("! Ligand bond parameters")
    for bond in ps.bonds:
        ti = ps.atoms[bond.atoms[0]].type
        tj = ps.atoms[bond.atoms[1]].type
        lines.append(f"{ti:<13s}{tj:<13s}{bond.k:>14.4f}{bond.r0:>11.4f}")
    lines.append("! End ligand bond parameters")
    lines.append("")

    # [angles]
    lines.append("[angles]")
    lines.append("! Ligand angle parameters")
    for angle in ps.angles:
        ti = ps.atoms[angle.atoms[0]].type
        tj = ps.atoms[angle.atoms[1]].type
        tk = ps.atoms[angle.atoms[2]].type
        lines.append(f"{ti:<13s}{tj:<13s}{tk:<13s}{angle.k:>14.4f}{angle.theta0:>11.3f}")
    lines.append("! End ligand angle parameters")
    lines.append("")

    # [torsions]
    lines.append("[torsions]")
    lines.append("! Ligand torsion parameters")
    for torsion in ps.propers:
        ti = ps.atoms[torsion.atoms[0]].type
        tj = ps.atoms[torsion.atoms[1]].type
        tk = ps.atoms[torsion.atoms[2]].type
        tl = ps.atoms[torsion.atoms[3]].type
        n_terms = len(torsion.terms)
        for idx, term in enumerate(torsion.terms):
            is_continuation = n_terms > 1 and idx < n_terms - 1
            rmult = -float(term.periodicity) if is_continuation else float(term.periodicity)
            # Q's md.f90 evaluates arg = rmult * phi - deltor without abs(rmult),
            # so a negative continuation multiplicity requires (-phase) % 360 to
            # preserve cos(n*phi - phase) and its derivative for phases != 0/180.
            written_phase = (-term.phase) % 360.0 if is_continuation else (term.phase % 360.0)
            if abs(written_phase - 360.0) < 5e-4:
                written_phase = 0.0
            lines.append(
                f"{ti:<13s}{tj:<13s}{tk:<13s}{tl:<13s}"
                f"{term.k:>13.6f}{rmult:>7.1f}{written_phase:>11.3f}{term.idivf:>6.1f}"
            )
    lines.append("! End Ligand torsion parameters")
    lines.append("")

    # [impropers]
    lines.append("[impropers]")
    lines.append("! Ligand improper parameters")
    seen_impropers: dict[tuple[str, str, str, str], tuple[float, float]] = {}
    for imp in ps.impropers:
        types = tuple(ps.atoms[a].type for a in imp.atoms)
        unordered_key = tuple(sorted(types))  # type: ignore[assignment]
        val = (round(imp.k, 9), round(imp.phase % 360.0, 6))
        if unordered_key in seen_impropers:
            if seen_impropers[unordered_key] != val:
                raise ValueError(
                    f"Ligand {ps.ligand_name!r}: conflicting improper parameters for types {types}"
                )
            continue
        seen_impropers[unordered_key] = val  # type: ignore[index]
        lines.append(
            f"{types[0]:<13s}{types[1]:<13s}{types[2]:<13s}{types[3]:<13s}"
            f"{imp.k:>13.6f}{imp.phase:>11.3f}"
        )
    lines.append("! End ligand improper parameters")

    return "\n".join(lines) + "\n"


def format_pdb(
    param_set: QParameterSet,
    *,
    residue_name: str | None = None,
) -> str:
    """Serialize ``param_set`` atomic coordinates to PDB ``HETATM`` lines."""
    res_name = residue_name or param_set.residue_name
    lines: list[str] = []
    for atom in param_set.atoms:
        lines.append(
            "{:6s}{:5d} {:<4s}{:1s}{:4s}{:1s}{:4d}{:1s}   {:8.3f}{:8.3f}{:8.3f}{:6.2f}{:6.2f}          {:>2s}{:2s}".format(
                "HETATM",
                atom.index + 1,
                atom.name,
                "",
                res_name,
                "",
                1,
                "",
                atom.coords[0],
                atom.coords[1],
                atom.coords[2],
                0.0,
                0.0,
                atom.element,
                "",
            )
        )
    return "\n".join(lines) + "\n"


def write_lib(
    param_set: QParameterSet,
    target: Path | str | TextIO,
    *,
    prefix: str | None = None,
    residue_name: str | None = None,
    include_provenance: bool | None = None,
    generator: str = "QligFEP.forcefields.smirnoff_q.write_lib",
) -> None:
    """Write Q ``.lib`` representation of ``param_set`` to a path or open file stream."""
    is_path = isinstance(target, (str, Path))
    inc_prov = is_path if include_provenance is None else include_provenance
    text = format_lib(
        param_set,
        prefix=prefix,
        residue_name=residue_name,
        include_provenance=inc_prov,
        generator=generator,
    )
    if is_path:
        Path(target).write_text(text, encoding="utf-8")
    else:
        target.write(text)


def write_prm(
    param_set: QParameterSet,
    target: Path | str | TextIO,
    *,
    prefix: str | None = None,
    include_provenance: bool | None = None,
    include_options: bool = True,
    generator: str = "QligFEP.forcefields.smirnoff_q.write_prm",
) -> None:
    """Write Q ``.prm`` representation of ``param_set`` to a path or open file stream."""
    is_path = isinstance(target, (str, Path))
    inc_prov = is_path if include_provenance is None else include_provenance
    text = format_prm(
        param_set,
        prefix=prefix,
        include_provenance=inc_prov,
        include_options=include_options,
        generator=generator,
    )
    if is_path:
        Path(target).write_text(text, encoding="utf-8")
    else:
        target.write(text)


def write_pdb(
    param_set: QParameterSet,
    target: Path | str | TextIO,
    *,
    residue_name: str | None = None,
) -> None:
    """Write PDB ``HETATM`` coordinates of ``param_set`` to a path or open file stream."""
    text = format_pdb(param_set, residue_name=residue_name)
    if isinstance(target, (str, Path)):
        Path(target).write_text(text, encoding="utf-8")
    else:
        target.write(text)
