"""Boresch (2003) restraint mathematics, standard-state corrections, and ligand symmetry.

Thermodynamic Cycle and Sign Convention
---------------------------------------
Consider the standard binding reaction in solution at standard concentration
C^0 = 1 M (corresponding to V^0 = 1660.539 A^3 per molecule):

    Apo(solv) + Lig(solv, 1 M)  --->  Complex(solv)        [dG_bind^0]

In the double-decoupling ABFE cycle with Boresch orientational/translational
restraints (6 internal degrees of freedom: r, theta_A, theta_B, phi_A, phi_B, phi_C):

1. Solvent decoupling (1 M solution -> vacuum/gas phase, unrestrained):
       Lig(solv, 1 M) ---> Lig(vac, 1 M)                   [+dG_decouple_solv]
   (Note: hydration free energy is dG_hyd = -dG_decouple_solv.)

2. Turn ON Boresch restraints in the decoupled/bulk 1 M standard state
   (restricting the free 1 M ligand to the bound-state anchor frame):
       Lig(vac, 1 M) ---> Lig(vac, restrained)             [+dG_restr_on_bulk > 0]
   Releasing the restraints in bulk is the reverse process:
       Lig(vac, restrained) ---> Lig(vac, 1 M)             [dG_restr_off_bulk = -dG_restr_on_bulk < 0]

3. Complex coupling (reverse of decoupling the restrained ligand from the pocket):
       Apo(solv) + Lig(vac, restrained) ---> Complex(solv, restrained)   [-dG_decouple_complex]

4. Release Boresch restraints in the bound complex:
       Complex(solv, restrained) ---> Complex(solv)        [-dG_restr_bound]
   (where +dG_restr_bound is the free energy cost of turning ON the restraints
   in the bound complex, measured in the complex `1.restr` stage).

Summing all steps around the cycle gives:

    dG_bind^0 = dG_decouple_solv
              - dG_decouple_complex
              - dG_restr_bound
              + dG_restr_on_bulk
              + dG_sym
              + dG_charge_corr

where:
- `analytical_dg_restr()` and `numerical_dg_restr()` return `dG_restr_on_bulk > 0`
  (typically +6 to +10 kcal/mol for standard force constants; tighter restraints
  give larger positive `dG_restr_on_bulk`).
- `dG_sym = -k_B T ln(sigma_lig / sigma_bound) <= 0` accounts for ligand
  rotational symmetry broken by labeling specific anchor atoms `(ia, ib, ic)`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from rdkit import Chem
from scipy.integrate import quad

#: Standard-state 1 M molecular volume in Angstrom^3.
V0_A3: float = 1660.539
#: Boltzmann constant in kcal / (mol * K).
KB_KCAL: float = 0.001987204259


@dataclass(frozen=True)
class BoreschParams:
    """Parameters defining a single 6-DOF Boresch restraint in Q.

    Atom indices (`iA, iB, iC, ia, ib, ic`) are 1-based Q topology atom serial
    numbers:
      - `iA, iB, iC`: protein anchor atoms (C-B-A)
      - `ia, ib, ic`: ligand anchor atoms (a-b-c)

    Coordinates and force constants:
      - `r0`: distance `iA - ia` in Angstrom
      - `thA0_deg`: angle `iB - iA - ia` in degrees
      - `thB0_deg`: angle `iA - ia - ib` in degrees
      - `phA0_deg`: dihedral `iC - iB - iA - ia` in degrees
      - `phB0_deg`: dihedral `iB - iA - ia - ib` in degrees
      - `phC0_deg`: dihedral `iA - ia - ib - ic` in degrees
      - `kr`: distance force constant in kcal / (mol * A^2)
      - `kthA, kthB, kphA, kphB, kphC`: angular force constants in kcal / (mol * rad^2)
    """

    iA: int
    iB: int
    iC: int
    ia: int
    ib: int
    ic: int
    r0: float
    thA0_deg: float
    thB0_deg: float
    phA0_deg: float
    phB0_deg: float
    phC0_deg: float
    kr: float
    kthA: float
    kthB: float
    kphA: float
    kphB: float
    kphC: float

    def to_q_line(self, ipsi: int = 0, lambda_restr: float = 1.0) -> str:
        """Format as a `[boresch_restraints]` line for Q `.inp` files."""
        return (
            f"{int(self.iA)} {int(self.iB)} {int(self.iC)} "
            f"{int(self.ia)} {int(self.ib)} {int(self.ic)} "
            f"{self.r0:.4f} {self.thA0_deg:.4f} {self.thB0_deg:.4f} "
            f"{self.phA0_deg:.4f} {self.phB0_deg:.4f} {self.phC0_deg:.4f} "
            f"{self.kr:.4f} {self.kthA:.4f} {self.kthB:.4f} "
            f"{self.kphA:.4f} {self.kphB:.4f} {self.kphC:.4f} "
            f"{int(ipsi)} {lambda_restr:.6f}"
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize parameters to a JSON-compatible dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> BoreschParams:
        """Construct `BoreschParams` from a mapping."""
        return cls(
            iA=int(data["iA"]),
            iB=int(data["iB"]),
            iC=int(data["iC"]),
            ia=int(data["ia"]),
            ib=int(data["ib"]),
            ic=int(data["ic"]),
            r0=float(data["r0"]),
            thA0_deg=float(data["thA0_deg"]),
            thB0_deg=float(data["thB0_deg"]),
            phA0_deg=float(data["phA0_deg"]),
            phB0_deg=float(data["phB0_deg"]),
            phC0_deg=float(data["phC0_deg"]),
            kr=float(data["kr"]),
            kthA=float(data["kthA"]),
            kthB=float(data["kthB"]),
            kphA=float(data["kphA"]),
            kphB=float(data["kphB"]),
            kphC=float(data["kphC"]),
        )


def _validate_restraint_params(params: BoreschParams, temperature: float) -> None:
    if temperature <= 0 or not np.isfinite(temperature):
        raise ValueError(f"temperature must be positive and finite, got {temperature}")
    if params.r0 <= 0 or not np.isfinite(params.r0):
        raise ValueError(f"r0 must be positive, got {params.r0}")
    for name, val in (("thA0_deg", params.thA0_deg), ("thB0_deg", params.thB0_deg)):
        if not (0.0 < val < 180.0):
            raise ValueError(f"{name} must lie strictly in (0, 180) deg, got {val}")
    for name, k in (
        ("kr", params.kr),
        ("kthA", params.kthA),
        ("kthB", params.kthB),
        ("kphA", params.kphA),
        ("kphB", params.kphB),
        ("kphC", params.kphC),
    ):
        if k <= 0 or not np.isfinite(k):
            raise ValueError(f"Force constant {name} must be positive and finite, got {k}")


def analytical_dg_restr(params: BoreschParams, temperature: float = 298.15) -> float:
    """Compute exact Boresch (2003) Eq. 14 analytical standard-state restraint free energy.

    Returns `dG_restr_on_bulk > 0` (kcal/mol): the free-energy cost of turning ON
    the 6-DOF harmonic restraint on a free 1 M ligand in bulk/vacuum. Releasing the
    restraint to the 1 M standard state has free energy `dG_restr_off_bulk = -dG_restr_on_bulk < 0`.

    With harmonic energy ``U = 0.5 * sum_i K_i * (xi - xi_0)^2``:

        dG_restr_on_bulk = -k_B T ln[
            (pi * r0^2 * sin(theta_A0) * sin(theta_B0) * (k_B T)^3)
            / (V0 * sqrt(Kr * KthA * KthB * KphA * KphB * KphC))
        ]
    """
    _validate_restraint_params(params, temperature)
    kt = KB_KCAL * temperature
    sin_a = float(np.sin(np.radians(params.thA0_deg)))
    sin_b = float(np.sin(np.radians(params.thB0_deg)))
    k_prod = params.kr * params.kthA * params.kthB * params.kphA * params.kphB * params.kphC
    ratio = (np.pi * (params.r0**2) * sin_a * sin_b * (kt**3)) / (V0_A3 * np.sqrt(k_prod))
    return float(-kt * np.log(ratio))


def _integrate_radial(r0: float, kr: float, beta: float) -> float:
    sigma = 1.0 / np.sqrt(beta * kr)
    lo = max(0.0, r0 - 12.0 * sigma)
    hi = r0 + 12.0 * sigma

    def integrand(r: float) -> float:
        return (r * r) * np.exp(-0.5 * beta * kr * (r - r0) ** 2)

    total = 0.0
    if lo > 0.0:
        val, _ = quad(integrand, 0.0, lo, epsabs=1e-14, epsrel=1e-12, limit=200)
        total += val
    val_mid, _ = quad(integrand, lo, hi, points=[r0], epsabs=1e-14, epsrel=1e-12, limit=200)
    total += val_mid
    val_tail, _ = quad(integrand, hi, np.inf, epsabs=1e-14, epsrel=1e-12, limit=200)
    return float(total + val_tail)


def _integrate_angle(th0_rad: float, kth: float, beta: float) -> float:
    sigma = 1.0 / np.sqrt(beta * kth)
    lo = max(0.0, th0_rad - 12.0 * sigma)
    hi = min(np.pi, th0_rad + 12.0 * sigma)

    def integrand(th: float) -> float:
        return np.sin(th) * np.exp(-0.5 * beta * kth * (th - th0_rad) ** 2)

    total = 0.0
    if lo > 0.0:
        val, _ = quad(integrand, 0.0, lo, epsabs=1e-14, epsrel=1e-12, limit=200)
        total += val
    val_mid, _ = quad(integrand, lo, hi, points=[th0_rad], epsabs=1e-14, epsrel=1e-12, limit=200)
    total += val_mid
    if hi < np.pi:
        val_hi, _ = quad(integrand, hi, np.pi, epsabs=1e-14, epsrel=1e-12, limit=200)
        total += val_hi
    return float(total)


def _integrate_dihedral(ph0_rad: float, kph: float, beta: float) -> float:
    ph0_wrapped = float(((ph0_rad + np.pi) % (2.0 * np.pi)) - np.pi)
    sigma = 1.0 / np.sqrt(beta * kph)
    width = 12.0 * sigma

    def integrand(ph: float) -> float:
        d = ((ph - ph0_wrapped + np.pi) % (2.0 * np.pi)) - np.pi
        return float(np.exp(-0.5 * beta * kph * d * d))

    # Include split points around the peak (and wrapped wings if peak is near +/- pi)
    cuts = [-np.pi, np.pi]
    for center in (ph0_wrapped, ph0_wrapped - 2.0 * np.pi, ph0_wrapped + 2.0 * np.pi):
        for p in (center - width, center, center + width):
            if -np.pi < p < np.pi:
                cuts.append(float(p))
    cuts = sorted(set(round(c, 12) for c in cuts))
    cuts[0] = -np.pi
    cuts[-1] = np.pi

    total = 0.0
    for a, b in zip(cuts, cuts[1:]):
        if b - a <= 1e-14:
            continue
        val, _ = quad(integrand, a, b, epsabs=1e-14, epsrel=1e-12, limit=200)
        total += val
    return float(total)


def numerical_dg_restr(
    params: BoreschParams,
    temperature: float = 298.15,
) -> tuple[float, float, float, str]:
    """Verify `analytical_dg_restr` via independent 1D SciPy quadrature.

    Integrates:
      - ``r^2 exp(-beta U_r)`` on ``[0, inf)``
      - ``sin(theta) exp(-beta U_theta)`` on ``[0, pi]`` for theta_A and theta_B
      - ``exp(-beta U_phi)`` on ``[-pi, pi]`` for phi_A, phi_B, and phi_C

    Returns:
        `(dg_num, dg_ana, abs_diff, warning_str)` using the exact same sign convention
        as `analytical_dg_restr` (`dG_restr_on_bulk > 0`). `warning_str` is empty when
        the analytical Gaussian approximation agrees closely with quadrature and no
        collinearity or soft-restraint breakdown is detected.
    """
    _validate_restraint_params(params, temperature)
    kt = KB_KCAL * temperature
    beta = 1.0 / kt

    z_r = _integrate_radial(params.r0, params.kr, beta)
    z_tha = _integrate_angle(np.radians(params.thA0_deg), params.kthA, beta)
    z_thb = _integrate_angle(np.radians(params.thB0_deg), params.kthB, beta)
    z_pha = _integrate_dihedral(np.radians(params.phA0_deg), params.kphA, beta)
    z_phb = _integrate_dihedral(np.radians(params.phB0_deg), params.kphB, beta)
    z_phc = _integrate_dihedral(np.radians(params.phC0_deg), params.kphC, beta)

    z_num = z_r * z_tha * z_thb * z_pha * z_phb * z_phc
    dg_num = float(-kt * np.log(z_num / (8.0 * np.pi**2 * V0_A3)))
    dg_ana = analytical_dg_restr(params, temperature=temperature)
    abs_diff = float(abs(dg_num - dg_ana))

    warnings_list: list[str] = []
    if abs_diff > 0.05:
        warnings_list.append(
            f"Analytical Boresch correction deviates from numerical quadrature by "
            f"{abs_diff:.4f} kcal/mol (> 0.05 kcal/mol); restraint may be too soft or anharmonic."
        )
    for label, th_deg, kth in (
        ("theta_A", params.thA0_deg, params.kthA),
        ("theta_B", params.thB0_deg, params.kthB),
    ):
        sig_deg = float(np.degrees(1.0 / np.sqrt(beta * kth)))
        margin = min(th_deg, 180.0 - th_deg)
        if margin < 3.0 * sig_deg:
            warnings_list.append(
                f"{label}={th_deg:.1f} deg is within 3*sigma ({sig_deg:.1f} deg) of collinearity."
            )
    for label, kph in (("phi_A", params.kphA), ("phi_B", params.kphB), ("phi_C", params.kphC)):
        sig_rad = float(1.0 / np.sqrt(beta * kph))
        if sig_rad > np.pi / 4.0:
            warnings_list.append(
                f"Soft dihedral force constant on {label} (sigma={np.degrees(sig_rad):.1f} deg > 45 deg)."
            )

    return dg_num, dg_ana, abs_diff, " ".join(warnings_list)


def _load_rdkit_mol(sdf_or_mol: str | Path | Chem.Mol) -> Chem.Mol:
    if isinstance(sdf_or_mol, Chem.Mol):
        return sdf_or_mol
    path = Path(sdf_or_mol)
    if not path.exists():
        raise FileNotFoundError(f"Ligand structure file not found: {path}")
    suffix = path.suffix.lower()
    mol = None
    if suffix in (".sdf", ".mol"):
        supplier = Chem.SDMolSupplier(str(path), removeHs=False, sanitize=True)
        for m in supplier:
            if m is not None:
                mol = m
                break
        if mol is None:
            mol = Chem.MolFromMolFile(str(path), removeHs=False, sanitize=True)
    elif suffix == ".mol2":
        mol = Chem.MolFromMol2File(str(path), removeHs=False, sanitize=True)
    elif suffix == ".pdb":
        mol = Chem.MolFromPDBFile(str(path), removeHs=False, sanitize=True)
    else:
        raise ValueError(f"Unsupported ligand structure format: {path}")
    if mol is None:
        raise ValueError(f"RDKit failed to parse molecule from {path}")
    return mol


def ligand_symmetry_number(sdf_or_mol: str | Path | Chem.Mol) -> int:
    """Return heavy-atom graph automorphism symmetry number `sigma_lig`."""
    mol = _load_rdkit_mol(sdf_or_mol)
    heavy = Chem.RemoveHs(mol)
    matches = heavy.GetSubstructMatches(heavy, uniquify=False, useChirality=True)
    return max(1, len(matches))


def ligand_symmetry_correction(
    sdf_or_mol: str | Path | Chem.Mol,
    temperature: float = 298.15,
    sigma_bound: int = 1,
) -> float:
    """Compute ligand rotational symmetry correction `dG_sym = -k_B T ln(sigma_lig / sigma_bound)`.

    Uses RDKit heavy-atom graph automorphisms (`GetSubstructMatches(..., uniquify=False)`).
    """
    if sigma_bound < 1:
        raise ValueError(f"sigma_bound must be >= 1, got {sigma_bound}")
    if temperature <= 0 or not np.isfinite(temperature):
        raise ValueError(f"temperature must be positive, got {temperature}")
    sigma_lig = ligand_symmetry_number(sdf_or_mol)
    return float(-KB_KCAL * temperature * np.log(sigma_lig / float(sigma_bound)))


def _calc_angles_deg(v1: np.ndarray, v2: np.ndarray) -> np.ndarray:
    """Angle in degrees between vectors `v1` and `v2` (shape `(..., 3)`)."""
    n1 = np.linalg.norm(v1, axis=-1)
    n2 = np.linalg.norm(v2, axis=-1)
    cos_th = np.sum(v1 * v2, axis=-1) / np.clip(n1 * n2, 1e-15, None)
    return np.degrees(np.arccos(np.clip(cos_th, -1.0, 1.0)))


def _calc_dihedrals_deg(p1: np.ndarray, p2: np.ndarray, p3: np.ndarray, p4: np.ndarray) -> np.ndarray:
    """IUPAC dihedral angle in `[-180, 180]` degrees for `(p1, p2, p3, p4)`."""
    b1 = p2 - p1
    b2 = p3 - p2
    b3 = p4 - p3
    n1 = np.cross(b1, b2)
    n2 = np.cross(b2, b3)
    b2_norm = np.linalg.norm(b2, axis=-1, keepdims=True)
    b2_hat = b2 / np.clip(b2_norm, 1e-15, None)
    x = np.sum(n1 * n2, axis=-1)
    y = np.sum(np.cross(n1, n2) * b2_hat, axis=-1)
    return np.degrees(np.arctan2(y, x))


def compute_boresch_coords(
    xyz: np.ndarray,
    indices: Sequence[int],
    one_based: bool = False,
) -> np.ndarray:
    """Compute the 6 Boresch internal coordinates `(r, thA, thB, phA, phB, phC)`.

    Args:
        xyz: Cartesian coordinates in Angstrom of shape `(N, 3)` or `(T, N, 3)`.
        indices: Six atom indices `(iA, iB, iC, ia, ib, ic)`.
        one_based: Set True if `indices` are 1-based topology/PDB serials.

    Returns:
        NumPy array of shape `(6,)` (for single frame) or `(T, 6)` (for trajectory)
        with columns `[r_A, thA_deg, thB_deg, phA_deg, phB_deg, phC_deg]` matching
        the IUPAC dihedral convention.
    """
    if len(indices) != 6:
        raise ValueError(f"Expected 6 anchor indices, got {len(indices)}")
    arr = np.asarray(xyz, dtype=float)
    single = arr.ndim == 2
    if single:
        arr = arr[None, :, :]
    elif arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"xyz must have shape (N, 3) or (T, N, 3), got {arr.shape}")

    idx = [int(i) - (1 if one_based else 0) for i in indices]
    if any(i < 0 or i >= arr.shape[1] for i in idx):
        raise IndexError(f"Anchor index out of bounds for N={arr.shape[1]} atoms: {indices}")

    pA, pB, pC, pa, pb, pc = (arr[:, k, :] for k in idx)

    r = np.linalg.norm(pa - pA, axis=-1)
    thA = _calc_angles_deg(pB - pA, pa - pA)
    thB = _calc_angles_deg(pA - pa, pb - pa)
    phA = _calc_dihedrals_deg(pC, pB, pA, pa)
    phB = _calc_dihedrals_deg(pB, pA, pa, pb)
    phC = _calc_dihedrals_deg(pA, pa, pb, pc)

    out = np.stack([r, thA, thB, phA, phB, phC], axis=-1)
    return out[0] if single else out
