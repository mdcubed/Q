"""Intermediate parameter representation and SMIRNOFF-to-Q converter (v2).

Defines ``QParameterSet`` and its immutable component dataclasses representing
Q force-field parameters extracted from an OpenFF ``Interchange`` without
lossy string parsing or legacy truncation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal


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
    coulomb_constant: float = 332.0637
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
