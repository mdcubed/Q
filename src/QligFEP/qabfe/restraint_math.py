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
    matches = heavy.GetSubstructMatches(heavy, uniquify=False, useChirality=True, maxMatches=10000)
    return max(1, len(matches))


def symmetry_correction_kcal(
    sigma_lig: int,
    temperature: float = 298.15,
    sigma_bound: int = 1,
) -> float:
    """Compute ``dG_sym = -k_B T ln(sigma_lig / sigma_bound)`` in kcal/mol."""
    if isinstance(sigma_lig, bool) or int(sigma_lig) < 1 or int(sigma_lig) != sigma_lig:
        raise ValueError(f"sigma_lig must be an integer >= 1, got {sigma_lig!r}")
    if isinstance(sigma_bound, bool) or int(sigma_bound) < 1 or int(sigma_bound) != sigma_bound:
        raise ValueError(f"sigma_bound must be an integer >= 1, got {sigma_bound!r}")
    if temperature <= 0 or not np.isfinite(temperature):
        raise ValueError(f"temperature must be positive and finite, got {temperature}")
    if int(sigma_lig) == int(sigma_bound):
        return 0.0
    return float(-KB_KCAL * temperature * np.log(float(sigma_lig) / float(sigma_bound)))


def ligand_symmetry_correction(
    sdf_or_mol: str | Path | Chem.Mol,
    temperature: float = 298.15,
    sigma_bound: int = 1,
) -> float:
    """Compute ligand rotational symmetry correction `dG_sym = -k_B T ln(sigma_lig / sigma_bound)`.

    Uses RDKit heavy-atom graph automorphisms (`GetSubstructMatches(..., uniquify=False)`).
    """
    sigma_lig = ligand_symmetry_number(sdf_or_mol)
    return symmetry_correction_kcal(sigma_lig, temperature=temperature, sigma_bound=sigma_bound)


def _kabsch_proper_rotation_rmsd(coords_ref: np.ndarray, coords_perm: np.ndarray) -> tuple[float, float]:
    """Return ``(rmsd_A, det_R)`` for the optimal proper rotation ``R in SO(3)`` aligning ``coords_perm`` to ``coords_ref``."""
    ref = np.asarray(coords_ref, dtype=float)
    mob = np.asarray(coords_perm, dtype=float)
    ref_c = ref - ref.mean(axis=0)
    mob_c = mob - mob.mean(axis=0)
    cov = mob_c.T @ ref_c
    u, _, vt = np.linalg.svd(cov)
    d = float(np.linalg.det(vt.T @ u.T))
    diag = np.diag([1.0, 1.0, 1.0 if d >= 0.0 else -1.0])
    rot = vt.T @ diag @ u.T
    det_r = float(np.linalg.det(rot))
    diff = mob_c @ rot.T - ref_c
    rmsd = float(np.sqrt(np.mean(np.sum(diff * diff, axis=1))))
    return rmsd, det_r


def anchor_symmetry_number(
    sdf_or_mol: str | Path | Chem.Mol,
    anchor_atoms: Sequence[int] | None = None,
    *,
    anchor_coords: Sequence[Sequence[float]] | None = None,
    rmsd_tol: float = 0.3,
    coord_match_tol: float = 0.25,
    max_matches: int = 10000,
) -> int:
    """Compute effective anchor symmetry number ``sigma_eff`` under proper 3D rigid rotations.

    Counts the size of the orbit of the restrained ligand anchor triple ``(ia, ib, ic)``
    under RDKit heavy-atom graph automorphisms that are realized as proper rigid-body
    rotations of the 3D conformer (Kabsch alignment in ``SO(3)`` with ``det(R) = +1``
    and heavy-atom ``RMSD < rmsd_tol``).

    Args:
        sdf_or_mol: RDKit ``Mol`` or path to a 3D ligand structure file (`.sdf`/`.mol`/`.mol2`/`.pdb`).
        anchor_atoms: Three 0-based ligand atom indices ``(ia, ib, ic)`` (either full-molecule
            heavy-atom indices or heavy-atom-only indices).
        anchor_coords: Alternative to ``anchor_atoms``: three 3D coordinates ``(3, 3)`` in
            Angstrom matched to heavy atoms in the conformer within ``coord_match_tol``.
        rmsd_tol: Maximum heavy-atom Kabsch RMSD (Angstrom) for an automorphism to qualify
            as a rigid-body rotation (default ``0.3``).
        coord_match_tol: Maximum distance (Angstrom) when matching ``anchor_coords`` to
            heavy atoms (default ``0.25``).
        max_matches: Maximum number of graph automorphisms enumerated by RDKit.

    Returns:
        Effective symmetry number ``sigma_eff >= 1``.
    """
    if rmsd_tol <= 0.0 or not np.isfinite(rmsd_tol):
        raise ValueError(f"rmsd_tol must be positive and finite, got {rmsd_tol}")

    mol = Chem.Mol(_load_rdkit_mol(sdf_or_mol))
    for atom in mol.GetAtoms():
        atom.SetIntProp("_qabfe_orig_idx", atom.GetIdx())
    heavy = Chem.RemoveHs(mol)
    n_heavy = heavy.GetNumAtoms()
    if n_heavy < 3:
        return 1
    if heavy.GetNumConformers() == 0:
        raise ValueError("A 3D conformer is required for anchor-aware symmetry calculation.")

    conf = heavy.GetConformer()
    coords = np.asarray(
        [[conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y, conf.GetAtomPosition(i).z] for i in range(n_heavy)],
        dtype=float,
    )
    if not np.isfinite(coords).all() or float(np.ptp(coords)) <= 1e-8:
        raise ValueError("Valid non-degenerate 3D coordinates are required for anchor-aware symmetry calculation.")

    orig_to_heavy: dict[int, int] = {}
    for h_idx, atom in enumerate(heavy.GetAtoms()):
        if atom.HasProp("_qabfe_orig_idx"):
            orig_to_heavy[atom.GetIntProp("_qabfe_orig_idx")] = h_idx

    if anchor_coords is not None:
        a_xyz = np.asarray(anchor_coords, dtype=float)
        if a_xyz.shape != (3, 3):
            raise ValueError(f"anchor_coords must have shape (3, 3), got {a_xyz.shape}")
        heavy_anchors: list[int] = []
        for pt in a_xyz:
            dists = np.linalg.norm(coords - pt[None, :], axis=1)
            best = int(np.argmin(dists))
            if float(dists[best]) > coord_match_tol:
                raise ValueError(
                    f"Anchor coordinate {pt.tolist()} is {dists[best]:.3f} A from nearest heavy atom "
                    f"(tolerance {coord_match_tol} A)."
                )
            heavy_anchors.append(best)
    elif anchor_atoms is not None:
        if len(anchor_atoms) != 3:
            raise ValueError(f"Expected 3 ligand anchor atoms, got {len(anchor_atoms)}")
        raw_idx = [int(i) for i in anchor_atoms]
        if all(i in orig_to_heavy for i in raw_idx):
            heavy_anchors = [orig_to_heavy[i] for i in raw_idx]
        elif all(0 <= i < n_heavy for i in raw_idx):
            heavy_anchors = raw_idx
        else:
            raise ValueError(f"Ligand anchor indices {raw_idx} do not map to heavy atoms (n_heavy={n_heavy}).")
    else:
        raise ValueError("Either anchor_atoms or anchor_coords must be provided for anchor_symmetry_number.")

    if len(set(heavy_anchors)) != 3:
        raise ValueError(f"Ligand anchor atoms must map to 3 distinct heavy atoms, got {heavy_anchors}")

    ha, hb, hc = heavy_anchors
    matches = heavy.GetSubstructMatches(heavy, uniquify=False, useChirality=True, maxMatches=max_matches)
    orbit: set[tuple[int, int, int]] = {(ha, hb, hc)}
    for match in matches:
        coords_perm = coords[list(match)]
        rmsd, det_r = _kabsch_proper_rotation_rmsd(coords, coords_perm)
        if det_r > 0.5 and rmsd < rmsd_tol:
            orbit.add((int(match[ha]), int(match[hb]), int(match[hc])))
    return max(1, len(orbit))


def resolve_ligand_symmetry(
    sdf_or_mol: str | Path | Chem.Mol | None = None,
    *,
    method: str = "off",
    ligand_sigma: int | None = None,
    anchor_atoms: Sequence[int] | None = None,
    anchor_coords: Sequence[Sequence[float]] | None = None,
    temperature: float = 298.15,
    sigma_bound: int = 1,
    rmsd_tol: float = 0.3,
) -> tuple[int, float, str]:
    """Resolve ``(ligand_sigma, dg_sym_kcal, sigma_method)`` according to F1 policy.

    - If ``ligand_sigma`` is supplied, uses ``sigma_method = "manual"``.
    - Else if ``method == "off"`` (default), returns ``(1, 0.0, "off")``.
    - Else if ``method == "anchor"``, computes ``sigma_eff`` via :func:`anchor_symmetry_number`
      when a ligand structure and anchor triple are available, else ``(1, 0.0, "anchor")``.
    """
    if ligand_sigma is not None:
        if isinstance(ligand_sigma, bool) or int(ligand_sigma) < 1 or int(ligand_sigma) != ligand_sigma:
            raise ValueError(f"ligand_sigma must be an integer >= 1, got {ligand_sigma!r}")
        sig = int(ligand_sigma)
        return sig, symmetry_correction_kcal(sig, temperature=temperature, sigma_bound=sigma_bound), "manual"

    if method == "off":
        return 1, 0.0, "off"
    if method == "anchor":
        if sdf_or_mol is None or (anchor_atoms is None and anchor_coords is None):
            return 1, 0.0, "anchor"
        sig = anchor_symmetry_number(
            sdf_or_mol,
            anchor_atoms=anchor_atoms,
            anchor_coords=anchor_coords,
            rmsd_tol=rmsd_tol,
        )
        return sig, symmetry_correction_kcal(sig, temperature=temperature, sigma_bound=sigma_bound), "anchor"
    raise ValueError(f"Unsupported symmetry_correction mode: {method!r}; expected 'off' or 'anchor'")


def resolve_posthoc_project_symmetry(
    project_dir: str | Path,
    manifest: Mapping[str, Any],
    *,
    mode: str = "abfe",
    boresch_params: BoreschParams | None = None,
    temperature: float = 298.15,
    symmetry_correction: str | None = None,
    ligand_sigma: int | None = None,
) -> tuple[int, float, str]:
    """Resolve ``(ligand_sigma, dg_sym_kcal, sigma_method)`` during post-hoc ABFE analysis.

    - ``ligand_sigma`` supplied -> manual override ``-k_B T ln(ligand_sigma)``.
    - ``symmetry_correction is None`` -> read ``dg_sym_kcal`` from ``run_manifest.json``.
    - ``symmetry_correction == "off"`` -> zero out symmetry correction ``(1, 0.0, "off")``.
    - ``symmetry_correction == "anchor"`` -> recompute proper 3D rigid-body anchor orbit
      from ``boresch_params.json``, ``complex/complex_merged.pdb``, and the ligand structure
      file recorded in ``run_manifest.json`` (raises ``ValueError`` if required inputs are missing).
    """
    if ligand_sigma is not None:
        return resolve_ligand_symmetry(None, ligand_sigma=ligand_sigma, temperature=temperature)

    if symmetry_correction is None:
        dg_sym = float(manifest.get("dg_sym_kcal", 0.0))
        eff_sigma = int(manifest.get("ligand_sigma", manifest.get("sigma_lig", 1)))
        sigma_method = str(manifest.get("sigma_method", "off" if dg_sym == 0.0 else "legacy"))
        return eff_sigma, dg_sym, sigma_method

    if symmetry_correction == "off":
        return 1, 0.0, "off"

    if symmetry_correction != "anchor":
        raise ValueError(
            f"Unsupported symmetry_correction mode: {symmetry_correction!r}; expected None, 'off', or 'anchor'"
        )

    if mode == "hydration":
        return 1, 0.0, "anchor"

    pdir = Path(project_dir)
    if boresch_params is None:
        bp_path = pdir / "boresch_params.json"
        if not bp_path.is_file():
            raise ValueError(
                f"Post-hoc symmetry_correction='anchor' requires boresch_params.json in {pdir}; "
                "use --ligand-sigma N or --symmetry-correction off instead."
            )
        import json as _json

        boresch_params = BoreschParams.from_dict(_json.loads(bp_path.read_text()))

    complex_pdb: Path | None = None
    for rel in (Path("complex") / "complex_merged.pdb", Path("2.complex") / "complex_merged.pdb"):
        cand = pdir / rel
        if cand.is_file():
            complex_pdb = cand
            break
    if complex_pdb is None:
        raise ValueError(
            f"Post-hoc symmetry_correction='anchor' requires complex/complex_merged.pdb in {pdir}; "
            "use --ligand-sigma N or --symmetry-correction off instead."
        )

    serial_xyz: dict[int, list[float]] = {}
    for line in complex_pdb.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith(("ATOM  ", "HETATM")) and len(line) >= 54:
            try:
                ser = int(line[6:11])
                serial_xyz[ser] = [float(line[30:38]), float(line[38:46]), float(line[46:54])]
            except ValueError:
                continue

    anchor_serials = (int(boresch_params.ia), int(boresch_params.ib), int(boresch_params.ic))
    missing = [s for s in anchor_serials if s not in serial_xyz]
    if missing:
        raise ValueError(
            f"Anchor serial(s) {missing} not found in {complex_pdb} for post-hoc symmetry_correction='anchor'."
        )
    anchor_xyz = [serial_xyz[s] for s in anchor_serials]

    cfg = manifest.get("config", {}) if isinstance(manifest.get("config"), Mapping) else {}
    sym_source: Path | None = None
    for key in ("ligand_sdf", "ligand_pdb"):
        raw = cfg.get(key)
        if raw:
            cand = Path(str(raw))
            if cand.is_file():
                sym_source = cand
                break
    if sym_source is None:
        raise ValueError(
            f"Post-hoc symmetry_correction='anchor' requires an existing ligand_sdf or ligand_pdb in "
            f"run_manifest.json['config'] for {pdir}; use --ligand-sigma N or --symmetry-correction off instead."
        )

    return resolve_ligand_symmetry(
        sym_source,
        method="anchor",
        anchor_coords=anchor_xyz,
        temperature=temperature,
    )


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
